"""Export the models for the in-browser demo (docs/demo/weights) as full-precision ONNX.

    python scripts/export_browser.py

Three files, the same weights the installed system runs:
  safety.onnx       YOLO26m, 640 px  (the accurate model)
  safety_fast.onnx  YOLO26s, 640 px  (the default model)
  wildlife.onnx     wildlife build, 512 px

The page keeps them in float32 on purpose: accuracy first. Measured on the held-out test sets with these exact
files: site safety 91.7% mAP@50 on 200 images (fast 89.8%), wildlife 96.8% mAP@50 on 216 photos.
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
    ap.add_argument("--out", default=str(ROOT / "docs/demo/weights"))
    a = ap.parse_args()
    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, weights, size in [("safety", a.safety, 640), ("safety_fast", a.safety_fast, 640), ("wildlife", a.wildlife, 512)]:
        tmp = Path(tempfile.mkdtemp(prefix="p2e_web_"))
        shutil.copy2(weights, tmp / f"{name}.pt")
        onnx_path = Path(YOLO(str(tmp / f"{name}.pt")).export(format="onnx", imgsz=size, opset=17, simplify=True))
        shutil.copy2(onnx_path, out / f"{name}.onnx")
        print(name, out / f"{name}.onnx", round((out / f"{name}.onnx").stat().st_size / 1e6, 1), "MB")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
