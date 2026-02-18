"""
Mouse / cursor controller with smoothing, dead-zone filtering,
and multi-monitor support.

Translates normalised hand coordinates (0.0–1.0) from the webcam frame
into screen-space pixel coordinates and moves the system cursor via PyAutoGUI.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional, Tuple

import numpy as np
import pyautogui

from config import AppConfig, MouseConfig

logger = logging.getLogger(__name__)

# PyAutoGUI safety: disable the fail-safe corner pause so that the cursor
# can reach all edges.  We handle graceful exit ourselves.
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # remove per-call delay for maximum responsiveness


class MouseController:
    """
    Smoothed, multi-monitor-aware cursor controller.

    Features
    --------
    * Exponential moving-average smoothing for fluid motion.
    * Rolling-window average to reduce jitter.
    * Dead-zone filtering to ignore micro-hand-tremor.
    * Frame-margin mapping so the user doesn't need to reach the webcam edges.
    * Multi-monitor support via pyautogui.size() (reports full virtual desktop).
    * Click, double-click, right-click, and scroll delegation.
    """

    def __init__(self, config: AppConfig):
        self.cfg: MouseConfig = config.mouse

        # Screen dimensions (full virtual desktop on multi-monitor setups)
        self.screen_w, self.screen_h = pyautogui.size()
        logger.info("Screen size detected: %d x %d", self.screen_w, self.screen_h)

        # Smoothing state
        self._history: deque[Tuple[float, float]] = deque(
            maxlen=self.cfg.smoothing_window
        )
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None

        # Click state for double-click detection
        self._last_click_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def move(self, norm_x: float, norm_y: float) -> None:
        """
        Move the cursor to the position corresponding to normalised
        hand coordinates (0.0–1.0, origin top-left).

        Applies margin remapping, dead-zone, and smoothing.
        """
        # 1. Remap from frame-margin sub-region to 0..1
        margin = self.cfg.frame_margin
        rx = (norm_x - margin) / (1.0 - 2 * margin)
        ry = (norm_y - margin) / (1.0 - 2 * margin)
        rx = max(0.0, min(1.0, rx))
        ry = max(0.0, min(1.0, ry))

        # 2. Convert to screen pixels
        target_x = rx * self.screen_w
        target_y = ry * self.screen_h

        # 3. Rolling-window average
        self._history.append((target_x, target_y))
        if len(self._history) >= 2:
            arr = np.array(self._history)
            avg_x = float(np.mean(arr[:, 0]))
            avg_y = float(np.mean(arr[:, 1]))
        else:
            avg_x, avg_y = target_x, target_y

        # 4. Exponential smoothing
        if self._prev_x is not None:
            alpha = 1.0 / self.cfg.smoothing_factor
            smooth_x = self._prev_x + alpha * (avg_x - self._prev_x)
            smooth_y = self._prev_y + alpha * (avg_y - self._prev_y)
        else:
            smooth_x, smooth_y = avg_x, avg_y

        # 5. Dead-zone: skip if movement is negligible
        if self._prev_x is not None:
            dx = abs(smooth_x - self._prev_x) / self.screen_w
            dy = abs(smooth_y - self._prev_y) / self.screen_h
            if dx < self.cfg.dead_zone and dy < self.cfg.dead_zone:
                return  # ignore micro-jitter

        self._prev_x = smooth_x
        self._prev_y = smooth_y

        # 6. Clamp and move
        final_x = int(max(0, min(self.screen_w - 1, smooth_x)))
        final_y = int(max(0, min(self.screen_h - 1, smooth_y)))
        pyautogui.moveTo(final_x, final_y, _pause=False)

    def left_click(self) -> None:
        """Perform a left click (or double-click if within the window)."""
        now = time.monotonic()
        if (now - self._last_click_time) < self.cfg.double_click_window:
            pyautogui.doubleClick(_pause=False)
            logger.debug("Double click")
            self._last_click_time = 0.0  # reset
        else:
            pyautogui.click(_pause=False)
            logger.debug("Left click")
            self._last_click_time = now

    def right_click(self) -> None:
        """Perform a right click."""
        pyautogui.rightClick(_pause=False)
        logger.debug("Right click")

    def scroll(self, delta: float) -> None:
        """
        Scroll vertically.

        Parameters
        ----------
        delta : float
            Positive = scroll up, negative = scroll down.
            Magnitude determines speed.
        """
        clicks = int(delta * 10)  # scale to pyautogui scroll units
        if clicks != 0:
            pyautogui.scroll(clicks, _pause=False)

    def reset(self) -> None:
        """Clear smoothing history (e.g. when hand disappears)."""
        self._history.clear()
        self._prev_x = None
        self._prev_y = None
