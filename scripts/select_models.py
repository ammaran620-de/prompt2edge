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
    ap.add_argument("what", choices=["teacher", "latency"])
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    res = select_teacher(a.models) if a.what == "teacher" else latency(a.models)
    (ROOT / "results").mkdir(exist_ok=True)
    name = "teacher_selection" if a.what == "teacher" else "architecture_latency"
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "candidates"}, indent=2))
