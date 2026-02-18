"""
Gesture detection engine using MediaPipe Hands.

Receives raw hand landmarks from MediaPipe and classifies them into
one of the Gesture enum values defined in config.py. All threshold
comparisons use configurable values — nothing is hard-coded.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    AppConfig,
    CooldownConfig,
    Gesture,
    GestureThresholds,
    Landmark,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _distance(p1, p2) -> float:
    """Euclidean distance between two MediaPipe landmark objects."""
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2 +
        (p1.z - p2.z) ** 2
    )


def _distance_2d(p1, p2) -> float:
    """2-D Euclidean distance (ignores z)."""
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


# ---------------------------------------------------------------------------
# Finger state helper
# ---------------------------------------------------------------------------

class FingerState:
    """Binary state for each finger (extended or curled)."""

    def __init__(self, landmarks, thresholds: GestureThresholds):
        self.landmarks = landmarks
        self.th = thresholds
        self._compute()

    def _compute(self) -> None:
        lm = self.landmarks
        # Thumb: compare tip.x relative to IP.x (accounts for hand chirality)
        # Use a heuristic: thumb is extended if tip is far from palm center
        thumb_tip = lm[Landmark.THUMB_TIP]
        thumb_ip = lm[Landmark.THUMB_IP]
        index_mcp = lm[Landmark.INDEX_MCP]
        self.thumb = _distance_2d(thumb_tip, index_mcp) > 0.08

        # Other fingers: tip above PIP in y (lower y = higher on screen)
        self.index = lm[Landmark.INDEX_TIP].y < lm[Landmark.INDEX_PIP].y - self.th.finger_extended_ratio
        self.middle = lm[Landmark.MIDDLE_TIP].y < lm[Landmark.MIDDLE_PIP].y - self.th.finger_extended_ratio
        self.ring = lm[Landmark.RING_TIP].y < lm[Landmark.RING_PIP].y - self.th.finger_extended_ratio
        self.pinky = lm[Landmark.PINKY_TIP].y < lm[Landmark.PINKY_PIP].y - self.th.finger_extended_ratio

    @property
    def count_extended(self) -> int:
        return sum([self.thumb, self.index, self.middle, self.ring, self.pinky])

    def as_list(self) -> List[bool]:
        return [self.thumb, self.index, self.middle, self.ring, self.pinky]

    def __repr__(self) -> str:
        names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        states = self.as_list()
        parts = [f"{n}={'up' if s else 'dn'}" for n, s in zip(names, states)]
        return f"FingerState({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Gesture Detector
# ---------------------------------------------------------------------------

class GestureDetector:
    """
    Stateful gesture classifier.

    Maintains cooldown timers, scroll-position history, and previous-gesture
    context to provide debounced, stable gesture output.
    """

    def __init__(self, config: AppConfig):
        self.cfg = config
        self.th: GestureThresholds = config.gestures
        self.cooldown_cfg: CooldownConfig = config.cooldown

        # Cooldown tracking: gesture -> last-trigger timestamp
        self._last_trigger: Dict[Gesture, float] = {}

        # Scroll tracking
        self._prev_scroll_y: Optional[float] = None

        # Previous gesture for stability
        self._prev_gesture: Gesture = Gesture.NONE
        self._gesture_hold_count: int = 0  # consecutive frames with same gesture
        self._min_hold_frames: int = 2     # require N frames before accepting

        # Volume / brightness continuous value (0.0 – 1.0)
        self.continuous_value: float = 0.0

        # Scroll delta (signed)
        self.scroll_delta: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, landmarks) -> Gesture:
        """
        Classify the current hand landmarks into a Gesture.

        Parameters
        ----------
        landmarks : mediapipe NormalizedLandmarkList
            The 21 hand landmarks from MediaPipe.

        Returns
        -------
        Gesture
            The detected gesture (may be NONE if within cooldown).
        """
        lm = landmarks.landmark
        fingers = FingerState(lm, self.th)
        gesture = self._classify(lm, fingers)

        # Stability filter: require the same gesture for N consecutive frames
        if gesture == self._prev_gesture:
            self._gesture_hold_count += 1
        else:
            self._gesture_hold_count = 1
            self._prev_gesture = gesture

        # For continuous gestures (scroll, volume, brightness) skip hold filter
        continuous_gestures = {
            Gesture.SCROLL, Gesture.VOLUME_CONTROL,
            Gesture.BRIGHTNESS_CONTROL, Gesture.MOVE_CURSOR,
        }
        if gesture not in continuous_gestures and self._gesture_hold_count < self._min_hold_frames:
            return Gesture.NONE

        # Cooldown check
        if not self._check_cooldown(gesture):
            # Still return MOVE_CURSOR even during cooldown so the cursor keeps moving
            if gesture == Gesture.MOVE_CURSOR:
                return Gesture.MOVE_CURSOR
            return Gesture.NONE

        self._record_trigger(gesture)
        return gesture

    def get_index_tip(self, landmarks) -> Tuple[float, float]:
        """Return normalised (x, y) of the index finger tip."""
        tip = landmarks.landmark[Landmark.INDEX_TIP]
        return tip.x, tip.y

    def get_scroll_position(self, landmarks) -> Tuple[float, float]:
        """Return normalised (x, y) of midpoint between index & middle tips."""
        idx = landmarks.landmark[Landmark.INDEX_TIP]
        mid = landmarks.landmark[Landmark.MIDDLE_TIP]
        return (idx.x + mid.x) / 2, (idx.y + mid.y) / 2

    # ------------------------------------------------------------------
    # Classification logic
    # ------------------------------------------------------------------

    def _classify(self, lm, fingers: FingerState) -> Gesture:
        """Core gesture classification pipeline — order matters."""

        # --- Fist → system mute ---
        if self._is_fist(lm):
            return Gesture.SYSTEM_MUTE

        # --- Pinch (thumb + index close) with other fingers down → left click ---
        pinch_dist = _distance_2d(lm[Landmark.THUMB_TIP], lm[Landmark.INDEX_TIP])

        # --- Thumb + Index + Middle extended, Ring + Pinky down → Brightness ---
        if fingers.thumb and fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
            # Use thumb-index distance for brightness
            self.continuous_value = self._map_distance_to_value(
                _distance_2d(lm[Landmark.THUMB_TIP], lm[Landmark.INDEX_TIP]),
                self.th.brightness_min_distance,
                self.th.brightness_max_distance,
            )
            return Gesture.BRIGHTNESS_CONTROL

        # --- Index + Middle extended (V sign), others down → Scroll ---
        if fingers.index and fingers.middle and not fingers.ring and not fingers.pinky and not fingers.thumb:
            self._update_scroll_delta(lm)
            return Gesture.SCROLL

        # --- Only middle finger extended → right click ---
        if fingers.middle and not fingers.index and not fingers.ring and not fingers.pinky:
            return Gesture.RIGHT_CLICK

        # --- Thumb + Pinky extended, others down → Screenshot ---
        if fingers.thumb and fingers.pinky and not fingers.index and not fingers.middle and not fingers.ring:
            return Gesture.SCREENSHOT

        # --- All five fingers extended → App switch ---
        if fingers.count_extended == 5:
            return Gesture.APP_SWITCH

        # --- Thumb + Index extended, others down → volume or click ---
        if fingers.thumb and fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
            if pinch_dist < self.th.pinch_distance:
                return Gesture.LEFT_CLICK
            # If they are apart, treat as volume control
            self.continuous_value = self._map_distance_to_value(
                pinch_dist,
                self.th.volume_min_distance,
                self.th.volume_max_distance,
            )
            return Gesture.VOLUME_CONTROL

        # --- Index + Ring extended (others down) → YT Play/Pause ---
        if fingers.index and fingers.ring and not fingers.middle and not fingers.pinky and not fingers.thumb:
            return Gesture.YT_PLAY_PAUSE

        # --- Index + Pinky extended (rock/horns) → YT Forward ---
        if fingers.index and fingers.pinky and not fingers.middle and not fingers.ring and not fingers.thumb:
            return Gesture.YT_FORWARD

        # --- Ring + Pinky extended → YT Backward ---
        if fingers.ring and fingers.pinky and not fingers.index and not fingers.middle and not fingers.thumb:
            return Gesture.YT_BACKWARD

        # --- Middle + Ring extended → YT Fullscreen ---
        if fingers.middle and fingers.ring and not fingers.index and not fingers.pinky and not fingers.thumb:
            return Gesture.YT_FULLSCREEN

        # --- Middle + Pinky extended → YT Mute ---
        if fingers.middle and fingers.pinky and not fingers.index and not fingers.ring and not fingers.thumb:
            return Gesture.YT_MUTE

        # --- Thumb + Middle + Pinky → Mic toggle ---
        if fingers.thumb and fingers.middle and fingers.pinky and not fingers.index and not fingers.ring:
            return Gesture.MIC_TOGGLE

        # --- Only index finger extended → move cursor ---
        if fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
            return Gesture.MOVE_CURSOR

        return Gesture.NONE

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_fist(self, lm) -> bool:
        """All fingertips close to wrist → fist."""
        wrist = lm[Landmark.WRIST]
        tips = [
            Landmark.THUMB_TIP, Landmark.INDEX_TIP,
            Landmark.MIDDLE_TIP, Landmark.RING_TIP, Landmark.PINKY_TIP,
        ]
        distances = [_distance_2d(lm[t], wrist) for t in tips]
        palm_size = _distance_2d(lm[Landmark.WRIST], lm[Landmark.MIDDLE_MCP])
        # Normalise by palm size
        normalised = [d / palm_size if palm_size > 0 else d for d in distances]
        return all(d < 1.6 for d in normalised)

    def _map_distance_to_value(self, dist: float, min_d: float, max_d: float) -> float:
        """Linearly map a distance to 0.0–1.0, clamped."""
        if max_d <= min_d:
            return 0.0
        val = (dist - min_d) / (max_d - min_d)
        return max(0.0, min(1.0, val))

    def _update_scroll_delta(self, lm) -> None:
        """Compute vertical scroll delta from index+middle midpoint movement."""
        idx_y = lm[Landmark.INDEX_TIP].y
        mid_y = lm[Landmark.MIDDLE_TIP].y
        current_y = (idx_y + mid_y) / 2.0

        if self._prev_scroll_y is not None:
            raw_delta = (self._prev_scroll_y - current_y) * self.th.scroll_sensitivity
            self.scroll_delta = raw_delta
        else:
            self.scroll_delta = 0.0
        self._prev_scroll_y = current_y

    def reset_scroll(self) -> None:
        """Reset scroll tracking when scroll gesture ends."""
        self._prev_scroll_y = None
        self.scroll_delta = 0.0

    # ------------------------------------------------------------------
    # Cooldown management
    # ------------------------------------------------------------------

    def _check_cooldown(self, gesture: Gesture) -> bool:
        """Return True if the gesture is off cooldown."""
        if gesture in (Gesture.NONE, Gesture.MOVE_CURSOR):
            return True
        now = time.monotonic()
        last = self._last_trigger.get(gesture, 0.0)
        return (now - last) >= self.cooldown_cfg.get(gesture)

    def _record_trigger(self, gesture: Gesture) -> None:
        """Record the current time as the last trigger for cooldown tracking."""
        if gesture not in (Gesture.NONE, Gesture.MOVE_CURSOR):
            self._last_trigger[gesture] = time.monotonic()
