"""Export the models for the in-browser demo (docs/demo): ONNX, then INT8 with ONNX Runtime static quantization.

    python scripts/export_browser.py --safety work/train/edge_human/weights/best.pt \
        --wildlife work/builds/wildlife/train/run/weights/best.pt

Calibration uses each model's own training images. The box-decoding part of the head is left in float, because
it mixes pixel coordinates and class scores in one tensor. Measured on the held-out test sets afterwards:
site safety 89.1% mAP@50 on 200 images, wildlife 96.4% mAP@50 on 216 photos.
"""
from __future__ import annotations

import argparse
import glob
import random
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.runtime.detector import letterbox  # noqa: E402


def quantize(onnx_path: Path, out: Path, calib: list[str], size: int) -> None:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(calib)

        def get_next(self):
            f = next(self.it, None)
            if f is None:
                return None
            img, _, _ = letterbox(cv2.imread(f), size)
            return {"images": np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0}

    pre = onnx_path.with_name(onnx_path.stem + "_pre.onnx")
    quant_pre_process(str(onnx_path), str(pre))
    nodes = [n.name for n in onnx.load(str(pre)).graph.node]
    head = [n for n in nodes if n.startswith("/model.23/") and "/cv2" not in n and "/cv3" not in n]
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, nodes_to_exclude=head)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safety", default=str(ROOT / "work/train/edge_human/weights/best.pt"))
    ap.add_argument("--safety-calib", default=str(ROOT / "work/human_ppe/images/train/*.jpg"))
    ap.add_argument("--wildlife", default=str(ROOT / "work/builds/wildlife/train/run/weights/best.pt"))
    ap.add_argument("--wildlife-calib", default=str(ROOT / "work/builds/wildlife/dataset/images/train/*.jpg"))
    ap.add_argument("--out", default=str(ROOT / "docs/demo/weights"))
    a = ap.parse_args()
    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, weights, calib, size in [("safety", a.safety, a.safety_calib, 640), ("wildlife", a.wildlife, a.wildlife_calib, 512)]:
        tmp = Path(tempfile.mkdtemp(prefix="p2e_web_"))
        shutil.copy2(weights, tmp / f"{name}.pt")
        onnx_path = Path(YOLO(str(tmp / f"{name}.pt")).export(format="onnx", imgsz=size, opset=17, simplify=True))
        files = sorted(glob.glob(calib))
        random.Random(0).shuffle(files)
        quantize(onnx_path, out / f"{name}.onnx", files[:120], size)
        print(name, out / f"{name}.onnx", round((out / f"{name}.onnx").stat().st_size / 1e6, 1), "MB")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
