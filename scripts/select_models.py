"""Pick the teacher and the deployment model with numbers, not by habit.

teacher   Scores candidate open-vocabulary teachers on the 80-image validation part
          of the TRAINING set (human labels). The 200-image test set is not touched.
latency   CPU latency (batch 1, 640 px, PyTorch) of candidate deployment architectures,
          so the accuracy/speed trade-off is explicit.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p2e.config import load_spec  # noqa: E402
from p2e.evaluate import evaluate  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.teachers import build_teacher  # noqa: E402

WORK = Path(os.environ.get("P2E_WORK", ROOT / "work"))
SPEC = ROOT / "configs" / "construction_ppe.yaml"


def select_teacher(candidates: list[str]) -> dict:
    spec = load_spec(SPEC)
    imgs = list_images(WORK / "human_ppe" / "images" / "val")
    ident = {i: n for i, n in enumerate(spec.class_names)}
    out = []
    for w in candidates:
        s = dataclasses.replace(spec, teacher_weights=w,
                                classes=[dataclasses.replace(c, teacher_conf=0.01) for c in spec.classes])
        r = evaluate(build_teacher(s, "yoloe").predict, imgs, ident, spec.class_names, w)
        out.append(r)
        print(w, r["map50"], r["ms_per_image"], flush=True)
    best = max(out, key=lambda r: r["map50"] or 0)
    return {"selection_set": f"{len(imgs)} validation images from the training split (human labels); test set untouched",
            "candidates": out, "chosen": best["model"]}


def calibrate_thresholds(weights: str) -> dict:
    """Per-class teacher confidence threshold that maximises F1 (IoU 0.5) on the
    same held-in validation images. Different teachers score differently, so a
    threshold that suits one can starve another of labels."""
    from p2e.datasets import read_yolo_labels
    from p2e.metrics import box_iou

    spec = load_spec(SPEC)
    imgs = list_images(WORK / "human_ppe" / "images" / "val")
    ident = {i: n for i, n in enumerate(spec.class_names)}
    s = dataclasses.replace(spec, teacher_weights=weights,
                            classes=[dataclasses.replace(c, teacher_conf=0.01) for c in spec.classes])
    teacher = build_teacher(s, "yoloe")
    frames = [cv2.imread(str(p)) for p in imgs]
    gts = [read_yolo_labels(p, ident, spec.class_names, (f.shape[1], f.shape[0])) for p, f in zip(imgs, frames)]
    preds = []
    for i in range(0, len(frames), 8):
        preds.extend(teacher.predict(frames[i:i + 8]))
    grid = np.round(np.concatenate([[0.01, 0.02, 0.03, 0.04], np.arange(0.05, 0.91, 0.05)]), 2)
    out = {}
    for c, name in enumerate(spec.class_names):
        rows = []
        for t in grid:
            tp = fp = fn = 0
            for (gb, gc), d in zip(gts, preds):
                g = gb[gc == c]
                m = (d.classes == c) & (d.scores >= t)
                pb = d.boxes[m][np.argsort(-d.scores[m])]
                ious = box_iou(pb, g)
                used = set()
                for k in range(len(pb)):
                    cand = [j for j in range(len(g)) if j not in used and ious[k, j] >= 0.5]
                    if cand:
                        used.add(max(cand, key=lambda j: ious[k, j]))
                        tp += 1
                    else:
                        fp += 1
                fn += len(g) - len(used)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            rows.append({"threshold": float(t), "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)})
        best = max(rows, key=lambda r: r["f1"])
        out[name] = {"chosen": best, "curve": rows}
        print(name, best, flush=True)
    return {"teacher": weights, "selection_set": f"{len(imgs)} held-in validation images (human labels); test untouched",
            "classes": out}


def latency(models: list[str], n: int = 40) -> dict:
    from ultralytics import YOLO

    frames = [cv2.imread(str(p)) for p in list_images(WORK / "human_ppe" / "images" / "val")[:n]]
    out = []
    for w in models:
        m = YOLO(w)
        for f in frames[:3]:
            m.predict(f, imgsz=640, device="cpu", verbose=False)
        t = time.perf_counter()
        for f in frames:
            m.predict(f, imgsz=640, device="cpu", verbose=False)
        ms = 1000 * (time.perf_counter() - t) / len(frames)
        params = sum(p.numel() for p in m.model.parameters()) / 1e6
        out.append({"model": w, "params_m": round(params, 1), "ms_per_image_pytorch_cpu": round(ms, 1)})
        print(out[-1], flush=True)
    return {"note": "PyTorch FP32, batch 1, 640 px, COCO weights (architecture speed only)", "results": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["teacher", "thresholds", "latency"])
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    if a.what == "teacher":
        res, name = select_teacher(a.models), "teacher_selection"
    elif a.what == "thresholds":
        res, name = calibrate_thresholds(a.models[0]), "teacher_thresholds"
    else:
        res, name = latency(a.models), "architecture_latency"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("candidates", "classes")}, indent=2))
