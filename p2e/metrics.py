"""Detection metrics computed the same way for every predictor.

Teacher, teacher-label edge model and human-label baseline are all scored by this
one function on the same human-labelled test images, so their numbers are
directly comparable. AP uses all-point interpolation (VOC2010+/COCO style).
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.flip(np.maximum.accumulate(np.flip(p)))
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def detection_metrics(gts: list[tuple[np.ndarray, np.ndarray]],
                      preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                      class_names: list[str]) -> dict:
    """gts: per image (boxes, classes). preds: per image (boxes, scores, classes)."""
    nc = len(class_names)
    per_class = {}
    ap50_all, ap_all = [], []
    for c in range(nc):
        n_gt = 0
        records = []  # (score, tp flags per IoU threshold)
        for (gb, gc), (pb, ps, pc) in zip(gts, preds):
            g = gb[gc == c]
            n_gt += len(g)
            m = pc == c
            p, s = pb[m], ps[m]
            order = np.argsort(-s)
            p, s = p[order], s[order]
            ious = box_iou(p, g)
            matched = np.zeros((len(IOU_THRESHOLDS), len(g)), bool)
            for k in range(len(p)):
                flags = np.zeros(len(IOU_THRESHOLDS), bool)
                for t_i, t in enumerate(IOU_THRESHOLDS):
                    if len(g) == 0:
                        continue
                    cand = np.where((ious[k] >= t) & ~matched[t_i])[0]
                    if cand.size:
                        j = cand[np.argmax(ious[k, cand])]
                        matched[t_i, j] = True
                        flags[t_i] = True
                records.append((float(s[k]), flags))
        if n_gt == 0:
            per_class[class_names[c]] = {"gt": 0, "ap50": None, "ap50_95": None}
            continue
        if not records:
            aps = np.zeros(len(IOU_THRESHOLDS))
            prec50 = rec50 = 0.0
        else:
            records.sort(key=lambda x: -x[0])
            tp = np.stack([f for _, f in records]).astype(np.float64)  # (P, T)
            ctp = np.cumsum(tp, axis=0)
            cfp = np.cumsum(1 - tp, axis=0)
            aps = []
            for t_i in range(len(IOU_THRESHOLDS)):
                rec = ctp[:, t_i] / n_gt
                prec = ctp[:, t_i] / np.maximum(ctp[:, t_i] + cfp[:, t_i], 1e-9)
                aps.append(average_precision(rec, prec))
            aps = np.array(aps)
            rec50 = float(ctp[-1, 0] / n_gt)
            prec50 = float(ctp[-1, 0] / max(len(records), 1))
        per_class[class_names[c]] = {"gt": int(n_gt), "ap50": round(float(aps[0]), 4),
                                     "ap50_95": round(float(aps.mean()), 4)}
        ap50_all.append(aps[0])
        ap_all.append(aps.mean())
    return {"map50": round(float(np.mean(ap50_all)), 4) if ap50_all else None,
            "map50_95": round(float(np.mean(ap_all)), 4) if ap_all else None,
            "per_class": per_class}
