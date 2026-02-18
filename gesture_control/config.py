"""
Configuration module for AI Gesture Control Application.

All tunable parameters, gesture mappings, and platform-specific settings
are centralized here. No magic numbers should exist elsewhere in the codebase.
"""

import platform
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
CURRENT_OS: str = platform.system()  # "Darwin" | "Windows" | "Linux"
IS_MACOS: bool = CURRENT_OS == "Darwin"
IS_WINDOWS: bool = CURRENT_OS == "Windows"


# ---------------------------------------------------------------------------
# Gesture enumeration
# ---------------------------------------------------------------------------
class Gesture(Enum):
    """Every recognised gesture the system can detect."""
    NONE = auto()
    MOVE_CURSOR = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    DOUBLE_CLICK = auto()
    SCROLL = auto()
    VOLUME_CONTROL = auto()
    SYSTEM_MUTE = auto()
    YT_PLAY_PAUSE = auto()
    YT_FORWARD = auto()
    YT_BACKWARD = auto()
    YT_FULLSCREEN = auto()
    YT_MUTE = auto()
    MIC_TOGGLE = auto()
    APP_SWITCH = auto()
    SCREENSHOT = auto()
    BRIGHTNESS_CONTROL = auto()


# ---------------------------------------------------------------------------
# MediaPipe hand landmark indices (for readability)
# ---------------------------------------------------------------------------
class Landmark:
    """MediaPipe hand-landmark indices."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# ---------------------------------------------------------------------------
# Camera settings
# ---------------------------------------------------------------------------
@dataclass
class CameraConfig:
    """Webcam capture settings."""
    device_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    flip_horizontal: bool = True  # mirror mode


# ---------------------------------------------------------------------------
# MediaPipe settings
# ---------------------------------------------------------------------------
@dataclass
class MediaPipeConfig:
    """MediaPipe Hands solution parameters."""
    max_num_hands: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    model_complexity: int = 1  # 0 = lite, 1 = full


# ---------------------------------------------------------------------------
# Mouse / cursor control
# ---------------------------------------------------------------------------
@dataclass
class MouseConfig:
    """Cursor movement parameters."""
    # Smoothing factor (0 = no smoothing, higher = smoother but laggier)
    smoothing_factor: float = 5.0
    # Number of past positions to average over
    smoothing_window: int = 5
    # Dead-zone radius in normalised coordinates (ignore micro-jitter)
    dead_zone: float = 0.008
    # Frame-to-screen coordinate mapping margins (percentage of frame to skip
    # around edges so the user doesn't need to reach the extreme corners)
    frame_margin: float = 0.1
    # Click detection: pinch distance threshold (normalised)
    pinch_threshold: float = 0.045
    # Double-click window in seconds
    double_click_window: float = 0.35


# ---------------------------------------------------------------------------
# Gesture detection thresholds
# ---------------------------------------------------------------------------
@dataclass
class GestureThresholds:
    """Distance / angle thresholds for gesture classification."""
    # Pinch: thumb-tip to index-tip normalised distance
    pinch_distance: float = 0.045
    # Fist: all fingertip-to-palm distances below this
    fist_threshold: float = 0.08
    # Finger "extended" if tip is above PIP by at least this ratio
    finger_extended_ratio: float = 0.02
    # Scroll sensitivity multiplier
    scroll_sensitivity: float = 3.0
    # Volume: min / max thumb-index distance mapped to 0-100 %
    volume_min_distance: float = 0.03
    volume_max_distance: float = 0.25
    # Brightness: same mapping
    brightness_min_distance: float = 0.03
    brightness_max_distance: float = 0.25


# ---------------------------------------------------------------------------
# Cooldown / debounce
# ---------------------------------------------------------------------------
@dataclass
class CooldownConfig:
    """Per-gesture cooldown in seconds to prevent repeated triggers."""
    default: float = 0.5
    overrides: Dict[Gesture, float] = field(default_factory=lambda: {
        Gesture.LEFT_CLICK: 0.4,
        Gesture.RIGHT_CLICK: 0.5,
        Gesture.DOUBLE_CLICK: 0.6,
        Gesture.SCROLL: 0.05,          # near-continuous
        Gesture.VOLUME_CONTROL: 0.05,
        Gesture.BRIGHTNESS_CONTROL: 0.05,
        Gesture.SYSTEM_MUTE: 1.0,
        Gesture.MIC_TOGGLE: 1.0,
        Gesture.YT_PLAY_PAUSE: 0.8,
        Gesture.YT_FORWARD: 0.6,
        Gesture.YT_BACKWARD: 0.6,
        Gesture.YT_FULLSCREEN: 1.0,
        Gesture.YT_MUTE: 0.8,
        Gesture.APP_SWITCH: 1.0,
        Gesture.SCREENSHOT: 2.0,
    })

    def get(self, gesture: Gesture) -> float:
        return self.overrides.get(gesture, self.default)


# ---------------------------------------------------------------------------
# Overlay / HUD
# ---------------------------------------------------------------------------
@dataclass
class OverlayConfig:
    """On-screen display settings."""
    show_landmarks: bool = True
    show_fps: bool = True
    show_gesture_name: bool = True
    show_volume: bool = True
    show_mute_state: bool = True
    show_brightness: bool = True
    font_scale: float = 0.6
    font_thickness: int = 2
    # Colours in BGR
    text_colour: Tuple[int, int, int] = (0, 255, 0)
    landmark_colour: Tuple[int, int, int] = (0, 255, 255)
    connection_colour: Tuple[int, int, int] = (0, 200, 0)
    alert_colour: Tuple[int, int, int] = (0, 0, 255)


# ---------------------------------------------------------------------------
# Gesture-to-description mapping (for HUD display)
# ---------------------------------------------------------------------------
GESTURE_LABELS: Dict[Gesture, str] = {
    Gesture.NONE: "",
    Gesture.MOVE_CURSOR: "Move Cursor",
    Gesture.LEFT_CLICK: "Left Click",
    Gesture.RIGHT_CLICK: "Right Click",
    Gesture.DOUBLE_CLICK: "Double Click",
    Gesture.SCROLL: "Scrolling",
    Gesture.VOLUME_CONTROL: "Volume Control",
    Gesture.SYSTEM_MUTE: "System Mute",
    Gesture.YT_PLAY_PAUSE: "YT Play/Pause",
    Gesture.YT_FORWARD: "YT Forward",
    Gesture.YT_BACKWARD: "YT Backward",
    Gesture.YT_FULLSCREEN: "YT Fullscreen",
    Gesture.YT_MUTE: "YT Mute",
    Gesture.MIC_TOGGLE: "Mic Toggle",
    Gesture.APP_SWITCH: "App Switch",
    Gesture.SCREENSHOT: "Screenshot",
    Gesture.BRIGHTNESS_CONTROL: "Brightness",
}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
@dataclass
class LoggingConfig:
    """Application logging settings."""
    level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR
    log_to_file: bool = True
    log_file: str = "gesture_control.log"
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


# ---------------------------------------------------------------------------
# Aggregate application config
# ---------------------------------------------------------------------------
@dataclass
class AppConfig:
    """Top-level configuration container."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    mouse: MouseConfig = field(default_factory=MouseConfig)
    gestures: GestureThresholds = field(default_factory=GestureThresholds)
    cooldown: CooldownConfig = field(default_factory=CooldownConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
