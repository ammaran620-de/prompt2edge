"""Export the models for the in-browser demo (docs/demo/weights) as full-precision ONNX.

    python scripts/export_browser.py

Five files, the same weights the installed system runs:
  safety.onnx       YOLO26m, 640 px  (the accurate model)
  safety_fast.onnx  YOLO26s, 640 px  (the default model)
  wildlife.onnx     wildlife build, 512 px
  hardhat_cls.onnx  hard hat yes or no on head close-ups, 160 px (two-stage check)
  vest_cls.onnx     vest yes or no on torso close-ups, 128 px (two-stage check)

The page keeps them in float32 on purpose: accuracy first. Measured on the held-out test sets with these exact
files (scripts/browser_eval.py, results/browser): site safety 91.8% mAP@50 on 200 images (fast 89.7%), wildlife
96.8% mAP@50 on 216 photos. After a new safety_fast.onnx, run `scripts/browser_eval.py check` so the page's
graphics-card check (media/check.json) compares against the new model.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("P2E_WORK", ROOT / "work"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safety", default=str(WORK / "train/edge_human_m/weights/best.pt"))
    ap.add_argument("--safety-fast", default=str(WORK / "train/edge_human/weights/best.pt"))
    ap.add_argument("--wildlife", default=str(WORK / "builds/wildlife/train/run/weights/best.pt"))
    ap.add_argument("--hardhat", default=str(WORK / "train/cls_helmet_160/weights/best.pt"))
    ap.add_argument("--vest", default=str(WORK / "train/cls_vest/weights/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "docs/demo/weights"))
    a = ap.parse_args()
    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, weights, size in [("safety", a.safety, 640), ("safety_fast", a.safety_fast, 640), ("wildlife", a.wildlife, 512),
                                ("hardhat_cls", a.hardhat, 160), ("vest_cls", a.vest, 128)]:
        tmp = Path(tempfile.mkdtemp(prefix="p2e_web_"))
        shutil.copy2(weights, tmp / f"{name}.pt")
        onnx_path = Path(YOLO(str(tmp / f"{name}.pt")).export(format="onnx", imgsz=size, opset=17, simplify=True))
        shutil.copy2(onnx_path, out / f"{name}.onnx")
        print(name, out / f"{name}.onnx", round((out / f"{name}.onnx").stat().st_size / 1e6, 1), "MB")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
