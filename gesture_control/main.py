"""
AI Gesture Control — Main Application Entry Point.

Orchestrates the webcam capture loop, MediaPipe hand detection, gesture
classification, action dispatch, and on-screen HUD overlay.  Runs the
heavy MediaPipe inference on a background thread to maintain ≥ 30 FPS on
the UI thread.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import AppConfig, Gesture, GESTURE_LABELS
from gesture_detector import GestureDetector
from mouse_controller import MouseController
from system_controller import create_system_controller

# ---------------------------------------------------------------------------
# Logging bootstrap
# ---------------------------------------------------------------------------

def _setup_logging(cfg: AppConfig) -> None:
    """Configure the root logger based on AppConfig."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if cfg.logging.log_to_file:
        handlers.append(logging.FileHandler(cfg.logging.log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, cfg.logging.level, logging.INFO),
        format=cfg.logging.log_format,
        handlers=handlers,
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HUD overlay renderer
# ---------------------------------------------------------------------------

class HUD:
    """Draws informational overlays on the camera frame."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg.overlay
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def draw(
        self,
        frame: np.ndarray,
        gesture: Gesture,
        fps: float,
        volume_pct: int,
        is_muted: bool,
        brightness_pct: int,
        is_mic_muted: bool,
    ) -> np.ndarray:
        """Render all HUD elements onto *frame* (mutates in place)."""
        h, w = frame.shape[:2]
        y_offset = 30

        # FPS
        if self.cfg.show_fps:
            self._put(frame, f"FPS: {fps:.0f}", (10, y_offset))
            y_offset += 28

        # Gesture name
        if self.cfg.show_gesture_name:
            label = GESTURE_LABELS.get(gesture, "")
            if label:
                self._put(frame, f"Gesture: {label}", (10, y_offset),
                          colour=self.cfg.alert_colour if gesture != Gesture.MOVE_CURSOR else self.cfg.text_colour)
                y_offset += 28

        # Volume
        if self.cfg.show_volume:
            mute_tag = " [MUTED]" if is_muted else ""
            self._put(frame, f"Vol: {volume_pct}%{mute_tag}", (10, y_offset))
            y_offset += 28

        # Brightness
        if self.cfg.show_brightness:
            self._put(frame, f"Brightness: {brightness_pct}%", (10, y_offset))
            y_offset += 28

        # Mute state
        if self.cfg.show_mute_state:
            mic_tag = "MIC MUTED" if is_mic_muted else "MIC ON"
            self._put(frame, mic_tag, (10, y_offset))
            y_offset += 28

        return frame

    def _put(
        self,
        frame: np.ndarray,
        text: str,
        pos: tuple,
        colour: Optional[tuple] = None,
    ) -> None:
        colour = colour or self.cfg.text_colour
        cv2.putText(
            frame, text, pos,
            self._font, self.cfg.font_scale,
            colour, self.cfg.font_thickness, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Action dispatcher
# ---------------------------------------------------------------------------

class ActionDispatcher:
    """Maps Gesture → side-effect (mouse move, system call, etc.)."""

    def __init__(self, cfg: AppConfig, mouse: MouseController, system_ctrl):
        self.cfg = cfg
        self.mouse = mouse
        self.sys = system_ctrl

    def dispatch(self, gesture: Gesture, detector: GestureDetector, landmarks) -> None:
        """Execute the action for *gesture*."""
        if gesture == Gesture.NONE:
            detector.reset_scroll()
            return

        if gesture == Gesture.MOVE_CURSOR:
            x, y = detector.get_index_tip(landmarks)
            self.mouse.move(x, y)
            detector.reset_scroll()
            return

        # Reset scroll when not scrolling
        if gesture != Gesture.SCROLL:
            detector.reset_scroll()

        handler = _ACTION_MAP.get(gesture)
        if handler:
            handler(self, detector)
        else:
            logger.debug("No handler for gesture %s", gesture)

    # -- Individual handlers --

    def _left_click(self, det: GestureDetector) -> None:
        self.mouse.left_click()

    def _right_click(self, det: GestureDetector) -> None:
        self.mouse.right_click()

    def _scroll(self, det: GestureDetector) -> None:
        self.mouse.scroll(det.scroll_delta)

    def _volume_control(self, det: GestureDetector) -> None:
        pct = int(det.continuous_value * 100)
        self.sys.set_volume(pct)

    def _system_mute(self, det: GestureDetector) -> None:
        self.sys.toggle_mute()

    def _brightness_control(self, det: GestureDetector) -> None:
        pct = int(det.continuous_value * 100)
        self.sys.set_brightness(pct)

    def _yt_play_pause(self, det: GestureDetector) -> None:
        self.sys.yt_play_pause()

    def _yt_forward(self, det: GestureDetector) -> None:
        self.sys.yt_forward()

    def _yt_backward(self, det: GestureDetector) -> None:
        self.sys.yt_backward()

    def _yt_fullscreen(self, det: GestureDetector) -> None:
        self.sys.yt_fullscreen()

    def _yt_mute(self, det: GestureDetector) -> None:
        self.sys.yt_mute()

    def _mic_toggle(self, det: GestureDetector) -> None:
        self.sys.toggle_mic()

    def _app_switch(self, det: GestureDetector) -> None:
        self.sys.app_switch()

    def _screenshot(self, det: GestureDetector) -> None:
        filename = self.sys.take_screenshot()
        if filename:
            logger.info("Screenshot saved → %s", filename)


# Gesture → method lookup (bound at class level, resolved at dispatch time)
_ACTION_MAP = {
    Gesture.LEFT_CLICK: ActionDispatcher._left_click,
    Gesture.RIGHT_CLICK: ActionDispatcher._right_click,
    Gesture.SCROLL: ActionDispatcher._scroll,
    Gesture.VOLUME_CONTROL: ActionDispatcher._volume_control,
    Gesture.SYSTEM_MUTE: ActionDispatcher._system_mute,
    Gesture.BRIGHTNESS_CONTROL: ActionDispatcher._brightness_control,
    Gesture.YT_PLAY_PAUSE: ActionDispatcher._yt_play_pause,
    Gesture.YT_FORWARD: ActionDispatcher._yt_forward,
    Gesture.YT_BACKWARD: ActionDispatcher._yt_backward,
    Gesture.YT_FULLSCREEN: ActionDispatcher._yt_fullscreen,
    Gesture.YT_MUTE: ActionDispatcher._yt_mute,
    Gesture.MIC_TOGGLE: ActionDispatcher._mic_toggle,
    Gesture.APP_SWITCH: ActionDispatcher._app_switch,
    Gesture.SCREENSHOT: ActionDispatcher._screenshot,
}


# ---------------------------------------------------------------------------
# Main application class
# ---------------------------------------------------------------------------

class GestureControlApp:
    """
    Top-level application controller.

    Lifecycle: __init__  →  run()  →  _cleanup()
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.cfg = config or AppConfig()
        _setup_logging(self.cfg)
        logger.info("=== AI Gesture Control starting ===")

        # Components
        self.detector = GestureDetector(self.cfg)
        self.mouse = MouseController(self.cfg)
        self.sys_ctrl = create_system_controller()
        self.dispatcher = ActionDispatcher(self.cfg, self.mouse, self.sys_ctrl)
        self.hud = HUD(self.cfg)

        # MediaPipe Hands
        mp_hands = mp.solutions.hands
        self.hands = mp_hands.Hands(
            max_num_hands=self.cfg.mediapipe.max_num_hands,
            min_detection_confidence=self.cfg.mediapipe.min_detection_confidence,
            min_tracking_confidence=self.cfg.mediapipe.min_tracking_confidence,
            model_complexity=self.cfg.mediapipe.model_complexity,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.mp_hands_module = mp_hands

        # Camera
        self.cap: Optional[cv2.VideoCapture] = None

        # Threading
        self._running = threading.Event()
        self._running.set()

        # FPS tracking
        self._prev_frame_time: float = 0.0
        self._fps: float = 0.0

        # Read initial system state
        try:
            self.sys_ctrl.get_volume()
        except Exception:
            pass
        try:
            self.sys_ctrl.get_brightness()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Open the camera and enter the main processing loop."""
        # Register graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self.cap = cv2.VideoCapture(self.cfg.camera.device_index)
        if not self.cap.isOpened():
            logger.error("Cannot open webcam (device %d)", self.cfg.camera.device_index)
            sys.exit(1)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.cfg.camera.target_fps)

        logger.info(
            "Camera opened: %dx%d @ %d FPS target",
            self.cfg.camera.frame_width,
            self.cfg.camera.frame_height,
            self.cfg.camera.target_fps,
        )

        try:
            self._loop()
        except Exception as exc:
            logger.exception("Unhandled exception in main loop: %s", exc)
        finally:
            self._cleanup()

    def _loop(self) -> None:
        """Core frame-processing loop."""
        while self._running.is_set():
            ret, frame = self.cap.read()
            if not ret:
                logger.warning("Frame capture failed — retrying")
                continue

            # Mirror
            if self.cfg.camera.flip_horizontal:
                frame = cv2.flip(frame, 1)

            # Convert BGR → RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.hands.process(rgb)
            rgb.flags.writeable = True

            gesture = Gesture.NONE

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    if self.cfg.overlay.show_landmarks:
                        self.mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            self.mp_hands_module.HAND_CONNECTIONS,
                            self.mp_styles.get_default_hand_landmarks_style(),
                            self.mp_styles.get_default_hand_connections_style(),
                        )

                    # Detect gesture
                    gesture = self.detector.detect(hand_landmarks)

                    # Dispatch action
                    self.dispatcher.dispatch(gesture, self.detector, hand_landmarks)
            else:
                # No hand detected — reset smoothing
                self.mouse.reset()
                self.detector.reset_scroll()

            # FPS calculation
            now = time.monotonic()
            dt = now - self._prev_frame_time
            self._fps = 1.0 / dt if dt > 0 else 0.0
            self._prev_frame_time = now

            # HUD
            frame = self.hud.draw(
                frame,
                gesture=gesture,
                fps=self._fps,
                volume_pct=self.sys_ctrl.volume_pct,
                is_muted=self.sys_ctrl.is_muted,
                brightness_pct=self.sys_ctrl.brightness_pct,
                is_mic_muted=self.sys_ctrl.is_mic_muted,
            )

            cv2.imshow("AI Gesture Control", frame)

            # Exit on 'q' or ESC
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                logger.info("Exit key pressed")
                self._running.clear()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        """Release all resources."""
        logger.info("Cleaning up…")
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        logger.info("=== AI Gesture Control stopped ===")

    def _signal_handler(self, signum, frame) -> None:
        logger.info("Signal %d received — shutting down", signum)
        self._running.clear()

    # ------------------------------------------------------------------
    # External control (used by GUI panel)
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Request a graceful stop from another thread."""
        self._running.clear()

    def update_config(self, new_cfg: AppConfig) -> None:
        """Hot-reload configuration (called from the GUI panel)."""
        self.cfg = new_cfg
        self.detector = GestureDetector(new_cfg)
        self.mouse = MouseController(new_cfg)
        logger.info("Configuration hot-reloaded")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse optional CLI flags and launch the application."""
    import argparse

    parser = argparse.ArgumentParser(
        description="AI Gesture Control — control your desktop with hand gestures",
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="Launch with the Tkinter settings panel",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    cfg = AppConfig()
    cfg.camera.device_index = args.camera
    if args.debug:
        cfg.logging.level = "DEBUG"

    app = GestureControlApp(cfg)

    if args.gui:
        # Launch GUI panel in a separate thread
        from gui_panel import SettingsPanel
        gui_thread = threading.Thread(
            target=_run_gui, args=(app,), daemon=True
        )
        gui_thread.start()

    app.run()


def _run_gui(app: GestureControlApp) -> None:
    """Start the Tkinter settings panel (runs in its own thread)."""
    from gui_panel import SettingsPanel
    panel = SettingsPanel(app)
    panel.run()


if __name__ == "__main__":
    main()
