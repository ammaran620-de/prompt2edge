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

from p2e.config import RULE_KINDS, DetectorSpec, RuleSpec
from p2e.runtime.tracker import Track

EDGE_EPS = 1e-6  # shares of the frame
CUT_OFF = 0.01  # a box whose bottom is this close to the frame's bottom edge is cut off: the feet are out of view
LOWER_BODY = 0.25  # for a cut-off person, the lowest share of the visible box that stands in for the feet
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
    """True when (x, y) is inside the polygon or on its edge."""
    n = len(poly)
    for i in range(n):  # on an edge counts as inside: a worker standing on a zone line is in the zone
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) <= EDGE_EPS * max(1.0, abs(x2 - x1) + abs(y2 - y1)) \
                and min(x1, x2) - EDGE_EPS <= x <= max(x1, x2) + EDGE_EPS \
                and min(y1, y2) - EDGE_EPS <= y <= max(y1, y2) + EDGE_EPS:
            return True
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1:
            inside = not inside
    return inside


def check_polygon(poly, where: str) -> list[list[float]]:
    """A zone polygon as a list of [x, y] shares of the frame. Raises ValueError naming `where` when it is not."""
    if not isinstance(poly, (list, tuple)) or len(poly) < 3:
        raise ValueError(f"{where}: a zone needs at least 3 points, got {poly!r}")
    out = []
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2 \
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt):
            raise ValueError(f"{where}: each zone point must be [x, y], got {pt!r}")
        if not all(0.0 <= float(v) <= 1.0 for v in pt):
            raise ValueError(f"{where}: zone points are shares of the frame from 0 to 1, got {list(pt)!r}")
        out.append([float(pt[0]), float(pt[1])])
    return out


def feet_point(box: np.ndarray, frame_wh: tuple[int, int]) -> tuple[float, float]:
    """Bottom centre of a box as shares of the frame: where a person stands."""
    w, h = frame_wh
    return float((box[0] + box[2]) / 2) / w, float(box[3]) / h


def _segments_cross(a, b, c, d) -> bool:
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2, d3, d4 = side(c, d, a), side(c, d, b), side(a, b, c), side(a, b, d)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def cut_off_at_bottom(box: np.ndarray, frame_wh: tuple[int, int]) -> bool:
    return float(box[3]) >= (1.0 - CUT_OFF) * frame_wh[1]


def in_zone(box: np.ndarray, poly: list[list[float]], frame_wh: tuple[int, int]) -> bool:
    """True when the person stands in the zone.

    Normally that is the feet: the bottom centre of the box. When the box is cut off by the bottom of the frame
    the feet are out of view, so the lowest quarter of the visible body (its centre line) stands in for them.
    """
    fx, fy = feet_point(box, frame_wh)
    if point_in_polygon(fx, fy, poly):
        return True
    if not cut_off_at_bottom(box, frame_wh):
        return False
    top = fy - LOWER_BODY * float(box[3] - box[1]) / frame_wh[1]
    if point_in_polygon(fx, top, poly):
        return True
    n = len(poly)
    return any(_segments_cross((fx, top), (fx, fy), poly[i], poly[(i + 1) % n]) for i in range(n))


def violates(rule: RuleSpec, spec: DetectorSpec, subject: Track, tracks: list[Track],
             frame_wh: tuple[int, int]) -> bool:
    """True when the subject breaks the rule in this frame.

    A `polygon` in the params limits any rule to subjects whose feet are inside it (edge included; for a person
    cut off by the bottom of the frame, the lowest visible part of the body); without one the whole frame counts. For `zone_presence` the polygon is the rule itself, so it must be there.
    """
    p = rule.params
    if rule.kind not in RULE_KINDS:
        raise ValueError(f"Unknown rule kind {rule.kind!r}")
    poly = p.get("polygon")
    if rule.kind == "zone_presence":
        if not poly:
            raise ValueError(f"Rule {rule.name!r} is zone_presence and needs a zone polygon")
        return in_zone(subject.box, poly, frame_wh)
    if poly is not None and not in_zone(subject.box, poly, frame_wh):
        return False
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
    return True  # presence: the subject class itself is the event (an animal, a vehicle, an intruder)


@dataclass
class Candidate:
    rule: RuleSpec
    track: Track


class RuleEngine:
    def __init__(self, spec: DetectorSpec, rules: list[RuleSpec] | None = None,
                 min_subject_height: float = 0.0, judge=None) -> None:
        """`judge(rule, track, tracks, frame_wh)` may decide a frame's vote instead of `violates` (the two-stage
        check); it returns None to leave the decision to `violates`."""
        self.spec = spec
        self.judge = judge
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
                vote = self.judge(rule, t, tracks, frame_wh) if self.judge else None
                hist.append(violates(rule, self.spec, t, tracks, frame_wh) if vote is None else bool(vote))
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
