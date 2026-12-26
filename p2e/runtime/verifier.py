"""Second look before an alert goes out.

A candidate violation is re-checked on a zoomed crop around the subject. Small
items (a helmet, a vest) are often missed at full-frame resolution; at crop
resolution the detector sees them, and the false alarm is dropped. Only
candidates that still violate the rule on the crop become alerts.

For rules where the subject itself is the event (zone_presence, presence), the
crop must show the subject again: a box of the same class that overlaps the
original, at the main pass threshold. That box is then judged, so a person
re-found outside the zone is dropped too.
"""
from __future__ import annotations

import numpy as np

from p2e.config import DetectorSpec, RuleSpec
from p2e.metrics import box_iou
from p2e.runtime.detector import Detector
from p2e.runtime.rules import violates
from p2e.runtime.tracker import Track


class CropVerifier:
    def __init__(self, detector: Detector, spec: DetectorSpec, crop_imgsz: int = 320,
                 expand: float = 0.25, item_conf: float = 0.15, subject_conf: list[float] | None = None,
                 match_iou: float = 0.3) -> None:
        self.detector = detector
        self.spec = spec
        self.crop_imgsz = crop_imgsz
        self.expand = expand
        self.item_conf = item_conf
        self.subject_conf = subject_conf  # per-class thresholds of the main pass; None = item_conf
        self.match_iou = match_iou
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
        wh = (frame.shape[1], frame.shape[0])
        if rule.kind in ("zone_presence", "presence"):
            again = self._refind(subject, crop_tracks)
            still = again is not None and violates(rule, self.spec, again, crop_tracks, wh)
        else:
            # Keep the original subject box; add what the zoomed pass found around it.
            still = violates(rule, self.spec, subject, crop_tracks + [subject], wh)
        if not still:
            self.rejected += 1
        return still

    def _refind(self, subject: Track, crop_tracks: list[Track]) -> Track | None:
        """The crop box of the subject's class that best overlaps the subject, or None."""
        conf = self.subject_conf[subject.cls] if self.subject_conf else self.item_conf
        same = [t for t in crop_tracks if t.cls == subject.cls and t.score >= conf]
        if not same:
            return None
        ious = box_iou(subject.box[None], np.stack([t.box for t in same]))[0]
        best = int(np.argmax(ious))
        if ious[best] < self.match_iou:
            return None
        t = same[best]
        return Track(subject.track_id, subject.cls, t.box, t.score)
