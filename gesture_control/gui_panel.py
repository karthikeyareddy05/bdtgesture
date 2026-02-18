"""
Tkinter-based settings panel for real-time gesture sensitivity adjustment.

Runs in a separate thread alongside the main OpenCV loop.  Changes are
applied immediately via hot-reload on the parent GestureControlApp instance.
"""

from __future__ import annotations

import logging
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import AppConfig

if TYPE_CHECKING:
    from main import GestureControlApp

logger = logging.getLogger(__name__)


class SettingsPanel:
    """
    A non-blocking Tkinter GUI that exposes sliders for the most
    commonly adjusted parameters.
    """

    def __init__(self, app: GestureControlApp):
        self.app = app
        self.cfg: AppConfig = app.cfg
        self.root: tk.Tk | None = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Build and start the Tk main loop (blocking — call from thread)."""
        self.root = tk.Tk()
        self.root.title("Gesture Control — Settings")
        self.root.geometry("420x620")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        logger.info("Settings panel opened")

        try:
            self.root.mainloop()
        except Exception as exc:
            logger.error("Settings panel crashed: %s", exc)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = self.root
        pad = {"padx": 10, "pady": 4}

        # -- Title --
        ttk.Label(root, text="AI Gesture Control Settings",
                  font=("Helvetica", 14, "bold")).pack(pady=(12, 8))

        # -- Mouse section --
        self._section(root, "Mouse / Cursor")

        self.smoothing_var = self._slider(
            root, "Smoothing factor", 1.0, 15.0,
            self.cfg.mouse.smoothing_factor, **pad,
        )
        self.dead_zone_var = self._slider(
            root, "Dead-zone", 0.001, 0.05,
            self.cfg.mouse.dead_zone, resolution=0.001, **pad,
        )
        self.frame_margin_var = self._slider(
            root, "Frame margin", 0.0, 0.3,
            self.cfg.mouse.frame_margin, resolution=0.01, **pad,
        )

        # -- Gesture thresholds --
        self._section(root, "Gesture Thresholds")

        self.pinch_var = self._slider(
            root, "Pinch threshold", 0.01, 0.10,
            self.cfg.gestures.pinch_distance, resolution=0.005, **pad,
        )
        self.scroll_sens_var = self._slider(
            root, "Scroll sensitivity", 1.0, 10.0,
            self.cfg.gestures.scroll_sensitivity, **pad,
        )
        self.vol_max_var = self._slider(
            root, "Volume max distance", 0.10, 0.50,
            self.cfg.gestures.volume_max_distance, resolution=0.01, **pad,
        )

        # -- MediaPipe --
        self._section(root, "MediaPipe")

        self.detect_conf_var = self._slider(
            root, "Detection confidence", 0.3, 1.0,
            self.cfg.mediapipe.min_detection_confidence, resolution=0.05, **pad,
        )
        self.track_conf_var = self._slider(
            root, "Tracking confidence", 0.3, 1.0,
            self.cfg.mediapipe.min_tracking_confidence, resolution=0.05, **pad,
        )

        # -- Overlay toggles --
        self._section(root, "Overlay")

        self.show_landmarks_var = tk.BooleanVar(value=self.cfg.overlay.show_landmarks)
        ttk.Checkbutton(root, text="Show hand landmarks",
                        variable=self.show_landmarks_var,
                        command=self._apply).pack(anchor="w", **pad)

        self.show_fps_var = tk.BooleanVar(value=self.cfg.overlay.show_fps)
        ttk.Checkbutton(root, text="Show FPS",
                        variable=self.show_fps_var,
                        command=self._apply).pack(anchor="w", **pad)

        # -- Apply / Close --
        btn_frame = ttk.Frame(root)
        btn_frame.pack(pady=12)
        ttk.Button(btn_frame, text="Apply", command=self._apply).pack(side="left", padx=6)
        ttk.Button(btn_frame, text="Close", command=self._on_close).pack(side="left", padx=6)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _section(parent: tk.Tk, title: str) -> None:
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=10, pady=(10, 2))
        ttk.Label(parent, text=title, font=("Helvetica", 11, "bold")).pack(
            anchor="w", padx=10, pady=(2, 4),
        )

    @staticmethod
    def _slider(
        parent: tk.Tk,
        label: str,
        from_: float,
        to: float,
        initial: float,
        resolution: float = 0.1,
        **pack_kwargs,
    ) -> tk.DoubleVar:
        frame = ttk.Frame(parent)
        frame.pack(fill="x", **pack_kwargs)
        ttk.Label(frame, text=label, width=22).pack(side="left")
        var = tk.DoubleVar(value=initial)
        scale = tk.Scale(
            frame, from_=from_, to=to, resolution=resolution,
            orient="horizontal", variable=var, length=200,
        )
        scale.pack(side="right", fill="x", expand=True)
        return var

    # ------------------------------------------------------------------
    # Apply / close
    # ------------------------------------------------------------------

    def _apply(self) -> None:
        """Read all widget values and push a new AppConfig to the app."""
        cfg = AppConfig()

        # Mouse
        cfg.mouse.smoothing_factor = self.smoothing_var.get()
        cfg.mouse.dead_zone = self.dead_zone_var.get()
        cfg.mouse.frame_margin = self.frame_margin_var.get()

        # Gestures
        cfg.gestures.pinch_distance = self.pinch_var.get()
        cfg.gestures.scroll_sensitivity = self.scroll_sens_var.get()
        cfg.gestures.volume_max_distance = self.vol_max_var.get()

        # MediaPipe (note: changing these doesn't re-init the Hands object
        # at runtime — it takes effect on next restart)
        cfg.mediapipe.min_detection_confidence = self.detect_conf_var.get()
        cfg.mediapipe.min_tracking_confidence = self.track_conf_var.get()

        # Overlay
        cfg.overlay.show_landmarks = self.show_landmarks_var.get()
        cfg.overlay.show_fps = self.show_fps_var.get()

        self.app.update_config(cfg)
        logger.info("Settings applied via GUI")

    def _on_close(self) -> None:
        if self.root:
            self.root.destroy()
            self.root = None
        logger.info("Settings panel closed")
