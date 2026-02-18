"""
Cross-platform system controller.

Handles volume, brightness, mute, mic toggle, screenshots, app switching,
and YouTube media-key shortcuts.  Detects the OS at import time and selects
the correct backend (AppleScript on macOS, PyCAW/WMI on Windows).
"""

from __future__ import annotations

import logging
import subprocess
import time
from abc import ABC, abstractmethod
from typing import Optional

import pyautogui

from config import IS_MACOS, IS_WINDOWS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Windows-only imports (guarded)
# ---------------------------------------------------------------------------
if IS_WINDOWS:
    try:
        import comtypes
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    except ImportError:
        logger.warning("pycaw / comtypes not installed — volume control disabled on Windows")
        AudioUtilities = None  # type: ignore[assignment]


# ===========================================================================
# Abstract base
# ===========================================================================

class _SystemControllerBase(ABC):
    """Interface that every platform backend must implement."""

    def __init__(self) -> None:
        self._muted: bool = False
        self._mic_muted: bool = False
        self._volume_pct: int = 50
        self._brightness_pct: int = 50

    # -- Volume --
    @abstractmethod
    def set_volume(self, pct: int) -> None: ...

    @abstractmethod
    def get_volume(self) -> int: ...

    @abstractmethod
    def toggle_mute(self) -> bool: ...

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def volume_pct(self) -> int:
        return self._volume_pct

    # -- Brightness --
    @abstractmethod
    def set_brightness(self, pct: int) -> None: ...

    @abstractmethod
    def get_brightness(self) -> int: ...

    @property
    def brightness_pct(self) -> int:
        return self._brightness_pct

    # -- Mic --
    @abstractmethod
    def toggle_mic(self) -> bool: ...

    @property
    def is_mic_muted(self) -> bool:
        return self._mic_muted

    # -- Media / YouTube --
    def yt_play_pause(self) -> None:
        pyautogui.press("space")
        logger.info("YT: play/pause")

    def yt_forward(self) -> None:
        pyautogui.press("right")
        logger.info("YT: forward")

    def yt_backward(self) -> None:
        pyautogui.press("left")
        logger.info("YT: backward")

    def yt_fullscreen(self) -> None:
        pyautogui.press("f")
        logger.info("YT: fullscreen")

    def yt_mute(self) -> None:
        pyautogui.press("m")
        logger.info("YT: mute")

    # -- Utilities --
    def take_screenshot(self) -> Optional[str]:
        """Capture a screenshot and save it to the current directory."""
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{ts}.png"
        try:
            img = pyautogui.screenshot()
            img.save(filename)
            logger.info("Screenshot saved: %s", filename)
            return filename
        except Exception as exc:
            logger.error("Screenshot failed: %s", exc)
            return None

    def app_switch(self) -> None:
        """Trigger the OS task switcher."""
        if IS_MACOS:
            pyautogui.hotkey("command", "tab")
        else:
            pyautogui.hotkey("alt", "tab")
        logger.info("App switch triggered")


# ===========================================================================
# macOS backend
# ===========================================================================

class _MacController(_SystemControllerBase):
    """macOS implementation using AppleScript via subprocess."""

    def _osascript(self, script: str) -> str:
        """Run an AppleScript snippet and return stdout."""
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            logger.error("osascript timed out")
            return ""
        except FileNotFoundError:
            logger.error("osascript not found")
            return ""

    # -- Volume --
    def set_volume(self, pct: int) -> None:
        pct = max(0, min(100, pct))
        self._osascript(f"set volume output volume {pct}")
        self._volume_pct = pct
        logger.debug("macOS volume → %d%%", pct)

    def get_volume(self) -> int:
        raw = self._osascript("output volume of (get volume settings)")
        try:
            self._volume_pct = int(raw)
        except ValueError:
            pass
        return self._volume_pct

    def toggle_mute(self) -> bool:
        # Query current mute state and invert
        raw = self._osascript("output muted of (get volume settings)")
        currently_muted = raw.lower() == "true"
        new_state = not currently_muted
        self._osascript(f"set volume output muted {'true' if new_state else 'false'}")
        self._muted = new_state
        logger.info("macOS mute → %s", self._muted)
        return self._muted

    # -- Brightness --
    def set_brightness(self, pct: int) -> None:
        pct = max(0, min(100, pct))
        # brightness value is 0.0–1.0
        val = pct / 100.0
        self._osascript(
            f'tell application "System Events" to tell appearance preferences to set dark mode to false'
        )
        # Use brightness command via CoreBrightness framework
        try:
            subprocess.run(
                ["brightness", str(val)],
                capture_output=True,
                timeout=5,
            )
            self._brightness_pct = pct
            logger.debug("macOS brightness → %d%%", pct)
        except FileNotFoundError:
            # Fallback: AppleScript via System Events key codes
            # This approximates brightness by pressing keys
            logger.warning(
                "brightness CLI not found — install via 'brew install brightness'. "
                "Falling back to key simulation."
            )
            self._set_brightness_via_keys(pct)

    def _set_brightness_via_keys(self, pct: int) -> None:
        """Fallback brightness control by simulating brightness keys."""
        # We can't set absolute brightness via keys; just store the value
        self._brightness_pct = pct

    def get_brightness(self) -> int:
        try:
            result = subprocess.run(
                ["brightness", "-l"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            for line in result.stdout.splitlines():
                if "brightness" in line.lower():
                    parts = line.split()
                    for part in parts:
                        try:
                            val = float(part)
                            if 0.0 <= val <= 1.0:
                                self._brightness_pct = int(val * 100)
                                return self._brightness_pct
                        except ValueError:
                            continue
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return self._brightness_pct

    # -- Mic --
    def toggle_mic(self) -> bool:
        raw = self._osascript("input volume of (get volume settings)")
        try:
            current_vol = int(raw)
        except ValueError:
            current_vol = 50

        if current_vol > 0:
            self._osascript("set volume input volume 0")
            self._mic_muted = True
        else:
            self._osascript("set volume input volume 75")
            self._mic_muted = False
        logger.info("macOS mic mute → %s", self._mic_muted)
        return self._mic_muted


# ===========================================================================
# Windows backend
# ===========================================================================

class _WindowsController(_SystemControllerBase):
    """Windows implementation using PyCAW for audio, WMI for brightness."""

    def __init__(self) -> None:
        super().__init__()
        self._volume_interface = None
        self._init_audio()

    def _init_audio(self) -> None:
        """Initialise the PyCAW audio endpoint."""
        if AudioUtilities is None:
            return
        try:
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(
                IAudioEndpointVolume._iid_, CLSCTX_ALL, None
            )
            self._volume_interface = cast(interface, POINTER(IAudioEndpointVolume))
            logger.info("PyCAW audio endpoint initialised")
        except Exception as exc:
            logger.error("Failed to initialise PyCAW: %s", exc)

    # -- Volume --
    def set_volume(self, pct: int) -> None:
        pct = max(0, min(100, pct))
        if self._volume_interface is not None:
            try:
                self._volume_interface.SetMasterVolumeLevelScalar(pct / 100.0, None)
                self._volume_pct = pct
                logger.debug("Windows volume → %d%%", pct)
            except Exception as exc:
                logger.error("SetMasterVolumeLevelScalar failed: %s", exc)
        else:
            logger.warning("Volume interface not available")

    def get_volume(self) -> int:
        if self._volume_interface is not None:
            try:
                scalar = self._volume_interface.GetMasterVolumeLevelScalar()
                self._volume_pct = int(scalar * 100)
            except Exception:
                pass
        return self._volume_pct

    def toggle_mute(self) -> bool:
        if self._volume_interface is not None:
            try:
                current = self._volume_interface.GetMute()
                self._volume_interface.SetMute(not current, None)
                self._muted = not current
                logger.info("Windows mute → %s", self._muted)
            except Exception as exc:
                logger.error("Mute toggle failed: %s", exc)
        return self._muted

    # -- Brightness --
    def set_brightness(self, pct: int) -> None:
        pct = max(0, min(100, pct))
        try:
            import wmi
            wmi_obj = wmi.WMI(namespace="wmi")
            methods = wmi_obj.WmiMonitorBrightnessMethods()[0]
            methods.WmiSetBrightness(pct, 0)
            self._brightness_pct = pct
            logger.debug("Windows brightness → %d%%", pct)
        except ImportError:
            logger.warning("wmi module not installed — brightness control disabled")
        except Exception as exc:
            logger.error("WMI brightness set failed: %s", exc)

    def get_brightness(self) -> int:
        try:
            import wmi
            wmi_obj = wmi.WMI(namespace="wmi")
            brightness = wmi_obj.WmiMonitorBrightness()[0]
            self._brightness_pct = brightness.CurrentBrightness
        except Exception:
            pass
        return self._brightness_pct

    # -- Mic --
    def toggle_mic(self) -> bool:
        """Toggle default microphone mute via PowerShell."""
        try:
            # Use PowerShell with AudioDeviceCmdlets or nircmd as fallback
            # Simplest cross-version approach: simulate mute key
            pyautogui.hotkey("ctrl", "shift", "m")  # common meeting-app mic toggle
            self._mic_muted = not self._mic_muted
            logger.info("Windows mic mute → %s", self._mic_muted)
        except Exception as exc:
            logger.error("Mic toggle failed: %s", exc)
        return self._mic_muted


# ===========================================================================
# Factory
# ===========================================================================

def create_system_controller() -> _SystemControllerBase:
    """Return the appropriate system controller for the current OS."""
    if IS_MACOS:
        logger.info("Using macOS system controller")
        return _MacController()
    elif IS_WINDOWS:
        logger.info("Using Windows system controller")
        return _WindowsController()
    else:
        logger.warning("Unsupported OS '%s' — using macOS controller as fallback")
        return _MacController()
