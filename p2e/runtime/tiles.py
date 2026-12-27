"""Tiled detection for wide, high-resolution cameras.

A 2048-pixel frame shrunk to the detector's 640 pixels turns a distant worker into a few pixels. Here the frame is
also cut into overlapping tiles at full resolution, each tile is run through the same detector, and the boxes are
merged with the full-frame pass. A box that touches a tile's inner edge is dropped (the overlapping tile sees that
object whole). The full-frame boxes are all kept; a tile box is added only when it does not overlap a kept box of
the same class (share of the smaller box covered below `add_ios`), so tiles add objects the full frame missed and do
not add a second, partial box for one it already found.

Layouts: "RxC" covers the whole frame with R rows and C columns of tiles; "top:RxC" covers only the upper part of the
frame (where far-away people stand in most CCTV views), "top" meaning the upper `top_share` of the height.
"""
from __future__ import annotations

import numpy as np

from p2e.types import Detections


def tile_windows(w: int, h: int, layout: str, overlap: float = 0.25, top_share: float = 0.6) -> list[tuple[int, int, int, int]]:
    """Tile rectangles (x1, y1, x2, y2) in frame pixels for a layout like '2x2' or 'top:1x2'."""
    region_h = h
    if layout.startswith("top:"):
        layout, region_h = layout[4:], int(round(h * top_share))
    rows, cols = (int(v) for v in layout.lower().split("x"))
    tw = w / (cols - (cols - 1) * overlap) if cols > 1 else w
    th = region_h / (rows - (rows - 1) * overlap) if rows > 1 else region_h
    out = []
    for r in range(rows):
        for c in range(cols):
            x1 = int(round(c * tw * (1 - overlap)))
            y1 = int(round(r * th * (1 - overlap)))
            out.append((x1, y1, min(w, int(round(x1 + tw))), min(region_h, int(round(y1 + th)))))
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ov = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[ov < iou]
    return keep


def merge(parts: list[Detections], iou: float = 0.5) -> Detections:
    if not parts:
        return Detections.empty()
    boxes = np.concatenate([p.boxes for p in parts]).astype(np.float32)
    scores = np.concatenate([p.scores for p in parts]).astype(np.float32)
    classes = np.concatenate([p.classes for p in parts]).astype(np.int64)
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep += [int(idx[k]) for k in _nms(boxes[idx], scores[idx], iou)]
    keep = sorted(keep)
    return Detections(boxes[keep], scores[keep], classes[keep])


def _ios(a: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box's area, of box a against each of bs."""
    if not len(bs):
        return np.zeros(0)
    xx1, yy1 = np.maximum(a[0], bs[:, 0]), np.maximum(a[1], bs[:, 1])
    xx2, yy2 = np.minimum(a[2], bs[:, 2]), np.minimum(a[3], bs[:, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / np.maximum(np.minimum(area_a, area_b), 1e-6)


def add_new(full: Detections, tiles: list[Detections], add_ios: float = 0.3) -> Detections:
    """Keep every full-frame box; add tile boxes, best first, that overlap no kept box of their class."""
    boxes, scores, classes = [*full.boxes], [*full.scores], [*full.classes]
    if tiles:
        tb = np.concatenate([t.boxes for t in tiles]) if tiles else np.zeros((0, 4), np.float32)
        ts = np.concatenate([t.scores for t in tiles]) if tiles else np.zeros(0, np.float32)
        tc = np.concatenate([t.classes for t in tiles]) if tiles else np.zeros(0, np.int64)
        for i in ts.argsort()[::-1]:
            same = np.array([b for b, c in zip(boxes, classes) if c == tc[i]], np.float32).reshape(-1, 4)
            if not len(same) or _ios(tb[i], same).max() < add_ios:
                boxes.append(tb[i])
                scores.append(ts[i])
                classes.append(tc[i])
    if not boxes:
        return Detections.empty()
    return Detections(np.array(boxes, np.float32), np.array(scores, np.float32), np.array(classes, np.int64))


class TiledDetector:
    """Wraps a detector: full-frame pass plus tiles at full resolution, merged. Same call shape as a detector."""

    def __init__(self, detector, layout: str | None, overlap: float = 0.25, top_share: float = 0.6,
                 edge_px: float = 2.0, merge_iou: float = 0.5, add_ios: float = 0.3) -> None:
        self.detector, self.layout = detector, layout
        self.overlap, self.top_share, self.edge_px, self.merge_iou = overlap, top_share, edge_px, merge_iou
        self.add_ios = add_ios
        self.names = getattr(detector, "names", {})
        self.label = getattr(detector, "label", "")

    def _one(self, frame: np.ndarray, conf: float | None) -> Detections:
        full = self.detector([frame], conf=conf)[0]
        if not self.layout:
            return full
        h, w = frame.shape[:2]
        parts = []
        for x1, y1, x2, y2 in tile_windows(w, h, self.layout, self.overlap, self.top_share):
            d = self.detector([frame[y1:y2, x1:x2]], conf=conf)[0]
            if not len(d.boxes):
                continue
            b = d.boxes.copy()
            b[:, [0, 2]] += x1
            b[:, [1, 3]] += y1
            e = self.edge_px  # drop boxes cut by an inner tile edge; a neighbouring tile sees them whole
            cut = ((b[:, 0] <= x1 + e) & (x1 > 0)) | ((b[:, 2] >= x2 - e) & (x2 < w)) | \
                  ((b[:, 1] <= y1 + e) & (y1 > 0)) | ((b[:, 3] >= y2 - e) & (y2 < h))
            keep = ~cut
            parts.append(Detections(b[keep], d.scores[keep], d.classes[keep]))
        return add_new(full, [merge(parts, self.merge_iou)] if parts else [], self.add_ios)

    def __call__(self, frames: list[np.ndarray], imgsz: int | None = None, conf: float | None = None) -> list[Detections]:
        return [self._one(f, conf) for f in frames]
