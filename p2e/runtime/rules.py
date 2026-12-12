"""Alert rules on top of tracked detections.

Each rule is evaluated per tracked subject (for example a person). A violation
only becomes an alert after it holds in `min_frames` of the last `window`
analysed frames, and the same subject cannot re-alert within `cooldown_s`.
That debouncing is what keeps one bad frame from paging an operator.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from p2e.config import DetectorSpec, RuleSpec
from p2e.runtime.tracker import Track

REGIONS = {"top": (0.0, 0.30), "torso": (0.18, 0.65), "full": (0.0, 1.0)}


def region_box(box: np.ndarray, region: str) -> np.ndarray:
    lo, hi = REGIONS[region]
    x1, y1, x2, y2 = box
    h = y2 - y1
    return np.array([x1, y1 + lo * h, x2, y1 + hi * h], np.float32)


def overlap_fraction(item: np.ndarray, region: np.ndarray) -> float:
    """Share of the item's area that lies inside the region."""
    ix1, iy1 = max(item[0], region[0]), max(item[1], region[1])
    ix2, iy2 = min(item[2], region[2]), min(item[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (item[2] - item[0]) * (item[3] - item[1]))
    return inter / area


def has_item(subject: np.ndarray, items: list[np.ndarray], region: str, min_overlap: float) -> bool:
    reg = region_box(subject, region)
    return any(overlap_fraction(it, reg) >= min_overlap for it in items)


def box_gap(a: np.ndarray, b: np.ndarray) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1:
            inside = not inside
    return inside


def violates(rule: RuleSpec, spec: DetectorSpec, subject: Track, tracks: list[Track],
             frame_wh: tuple[int, int]) -> bool:
    p = rule.params
    if rule.kind == "missing_item":
        items = [t.box for t in tracks if t.cls == spec.index(p["item"])]
        return not has_item(subject.box, items, p.get("region", "full"), float(p.get("min_overlap", 0.3)))
    if rule.kind == "proximity":
        h = subject.box[3] - subject.box[1]
        others = [t.box for t in tracks if t.cls == spec.index(p["other"])]
        # A person mostly inside the other box (a forklift driver in the cab) is operating it, not at risk.
        inside = float(p.get("skip_inside", 0.6))
        others = [o for o in others if overlap_fraction(subject.box, o) < inside]
        return any(box_gap(subject.box, o) <= float(p.get("max_gap_heights", 0.5)) * h for o in others)
    if rule.kind == "presence":  # the subject class itself is the event (an animal, a vehicle, an intruder)
        return True
    if rule.kind == "zone_presence":
        w, hgt = frame_wh
        x = float((subject.box[0] + subject.box[2]) / 2) / w
        y = float(subject.box[3]) / hgt  # feet point
        return point_in_polygon(x, y, p["polygon"])
    raise ValueError(f"Unknown rule kind {rule.kind!r}")


@dataclass
class Candidate:
    rule: RuleSpec
    track: Track


class RuleEngine:
    def __init__(self, spec: DetectorSpec, rules: list[RuleSpec] | None = None,
                 min_subject_height: float = 0.0) -> None:
        self.spec = spec
        self.min_subject_height = min_subject_height
        self.rules = rules if rules is not None else spec.rules
        self._history: dict[tuple[str, int], deque] = defaultdict(deque)
        self._last_alert: dict[tuple[str, int], float] = {}
        self._seen: dict[tuple[str, int], float] = {}
        self.forget_after_s = 600.0

    def update(self, tracks: list[Track], frame_wh: tuple[int, int], now: float | None = None) -> list[Candidate]:
        now = time.monotonic() if now is None else now
        out = []
        for rule in self.rules:
            subj_cls = self.spec.index(rule.params.get("subject", "person"))
            for t in tracks:
                if t.cls != subj_cls:
                    continue
                if self.too_small(t, frame_wh):
                    continue
                key = (rule.name, t.track_id)
                hist = self._history[key]
                self._seen[key] = now
                hist.append(violates(rule, self.spec, t, tracks, frame_wh))
                while len(hist) > rule.window:
                    hist.popleft()
                if sum(hist) >= rule.min_frames and now - self._last_alert.get(key, -1e9) >= rule.cooldown_s:
                    self._last_alert[key] = now
                    out.append(Candidate(rule, t))
        for key in [k for k, ts in self._seen.items() if now - ts > self.forget_after_s]:
            self._seen.pop(key, None)
            self._history.pop(key, None)
            self._last_alert.pop(key, None)
        return out

    def too_small(self, track: Track, frame_wh: tuple[int, int]) -> bool:
        """True when a subject is too small in the frame to judge (shown, never alerted)."""
        return self.min_subject_height > 0 and (track.box[3] - track.box[1]) < self.min_subject_height * frame_wh[1]

    def reject(self, cand: Candidate, retry_after_s: float, now: float | None = None) -> None:
        """The second look said no: drop the evidence and allow a fresh decision after `retry_after_s`,
        instead of muting this person for the whole cooldown."""
        now = time.monotonic() if now is None else now
        key = (cand.rule.name, cand.track.track_id)
        self._history[key].clear()
        self._last_alert[key] = now - cand.rule.cooldown_s + retry_after_s
