"""Motion gate: skip the detector when a fixed camera shows nothing changing.

Most CCTV frames are an empty, static scene. Running the detector on them burns
CPU for nothing. The gate compares a tiny greyscale copy of each frame with a
running background; if almost nothing changed, and nothing was being tracked,
the frame is skipped. A periodic keep-alive still runs the detector so that a
person standing perfectly still is not missed for long.
"""
from __future__ import annotations

import time

import cv2
import numpy as np


class MotionGate:
    def __init__(self, width: int = 160, pixel_delta: int = 18, min_changed_fraction: float = 0.002,
                 learn_rate: float = 0.05, keepalive_s: float = 2.0) -> None:
        self.width = width
        self.pixel_delta = pixel_delta
        self.min_changed_fraction = min_changed_fraction
        self.learn_rate = learn_rate
        self.keepalive_s = keepalive_s
        self._bg: np.ndarray | None = None
        self._last_run = 0.0
        self.last_changed_fraction = 0.0

    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.width, max(1, int(h * self.width / w))), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)

    def should_run(self, frame: np.ndarray, has_active_tracks: bool, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        g = self._small(frame)
        if self._bg is None or self._bg.shape != g.shape:
            self._bg = g.copy()
            self._last_run = now
            return True
        diff = np.abs(g - self._bg)
        self.last_changed_fraction = float((diff > self.pixel_delta).mean())
        cv2.accumulateWeighted(g, self._bg, self.learn_rate)
        run = (has_active_tracks or self.last_changed_fraction >= self.min_changed_fraction
               or now - self._last_run >= self.keepalive_s)
        if run:
            self._last_run = now
        return run
