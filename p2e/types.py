"""Small shared types with no heavy dependencies (safe to import in the runtime)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray   # (N, 4) xyxy in pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) int, spec class index

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def __len__(self) -> int:
        return int(self.scores.shape[0])
