"""Small IoU tracker. Rules need stable ids across frames (for debouncing and
per-person cooldowns); a greedy IoU match is enough at CCTV analysis rates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p2e.metrics import box_iou


@dataclass
class Track:
    track_id: int
    cls: int
    box: np.ndarray
    score: float
    hits: int = 1
    missed: int = 0


class IouTracker:
    def __init__(self, iou_match: float = 0.3, max_missed: int = 10, min_hits: int = 2) -> None:
        self.iou_match = iou_match
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> list[Track]:
        """Match detections to tracks per class; return confirmed tracks seen this frame."""
        matched_det = set()
        for c in np.unique(np.concatenate([classes, np.array([t.cls for t in self.tracks], np.int64)])):
            t_idx = [i for i, t in enumerate(self.tracks) if t.cls == c]
            d_idx = [i for i, k in enumerate(classes) if k == c]
            if not t_idx or not d_idx:
                continue
            ious = box_iou(np.stack([self.tracks[i].box for i in t_idx]), boxes[d_idx])
            while True:
                if ious.size == 0:
                    break
                ti, di = np.unravel_index(np.argmax(ious), ious.shape)
                if ious[ti, di] < self.iou_match:
                    break
                tr = self.tracks[t_idx[ti]]
                d = d_idx[di]
                tr.box, tr.score = boxes[d].copy(), float(scores[d])
                tr.hits += 1
                tr.missed = -1  # incremented to 0 below
                matched_det.add(d)
                ious[ti, :] = -1
                ious[:, di] = -1
        for tr in self.tracks:
            tr.missed += 1
        for d in range(len(classes)):
            if d not in matched_det:
                self.tracks.append(Track(self._next_id, int(classes[d]), boxes[d].copy(), float(scores[d]), missed=0))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]

    @property
    def active(self) -> bool:
        return any(t.missed <= 2 for t in self.tracks)
