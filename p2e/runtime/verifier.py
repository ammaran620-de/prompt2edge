"""Second look before an alert goes out.

A candidate violation is re-checked on a zoomed crop around the subject. Small
items (a helmet, a vest) are often missed at full-frame resolution; at crop
resolution the detector sees them, and the false alarm is dropped. Only
candidates that still violate the rule on the crop become alerts.
"""
from __future__ import annotations

import numpy as np

from p2e.config import DetectorSpec, RuleSpec
from p2e.runtime.detector import Detector
from p2e.runtime.rules import violates
from p2e.runtime.tracker import Track


class CropVerifier:
    def __init__(self, detector: Detector, spec: DetectorSpec, crop_imgsz: int = 320,
                 expand: float = 0.25, item_conf: float = 0.15) -> None:
        self.detector = detector
        self.spec = spec
        self.crop_imgsz = crop_imgsz
        self.expand = expand
        self.item_conf = item_conf
        self.checked = 0
        self.rejected = 0

    def _crop(self, frame: np.ndarray, box: np.ndarray, other: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        boxes = np.stack([box] + other) if other else box[None]
        x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
        x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
        pw, ph = (x2 - x1) * self.expand, (y2 - y1) * self.expand
        h, w = frame.shape[:2]
        cx1, cy1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
        cx2, cy2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
        return frame[cy1:cy2, cx1:cx2], np.array([cx1, cy1, cx1, cy1], np.float32)

    def confirm(self, frame: np.ndarray, rule: RuleSpec, subject: Track, tracks: list[Track]) -> bool:
        if not rule.verify:
            return True
        self.checked += 1
        other = []
        if rule.kind == "proximity":
            oc = self.spec.index(rule.params["other"])
            other = [t.box for t in tracks if t.cls == oc]
        crop, offset = self._crop(frame, subject.box, other)
        if crop.size == 0:
            return True
        det = self.detector([crop], imgsz=self.crop_imgsz, conf=self.item_conf)[0]
        crop_tracks = [Track(-i - 1, int(c), b + offset, float(s)) for i, (b, s, c)
                       in enumerate(zip(det.boxes, det.scores, det.classes))]
        # Keep the original subject box; add what the zoomed pass found around it.
        still = violates(rule, self.spec, subject, crop_tracks + [subject], (frame.shape[1], frame.shape[0]))
        if not still:
            self.rejected += 1
        return still
