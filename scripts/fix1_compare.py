"""Fix 1: compare the installed model with the one retrained on extra indoor frames, class by class.

Both are scored as installed (OpenVINO INT8) on the same 200 test images with p2e.evaluate. The new model is
exported the same way as the installed one: INT8 calibration on its own training images.

    python scripts/fix1_compare.py --best work/train/edge_indoor/weights/best.pt \
        --calib work/human_ppe_indoor/data.yaml --test <construction-ppe>/images/val
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.datasets import CONSTRUCTION_PPE_MAP  # noqa: E402
from p2e.evaluate import evaluate, yolo_predictor  # noqa: E402
from p2e.frames import list_images  # noqa: E402

UNCLEAR = 0.01  # changes smaller than 1 point are within training noise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "fix1_indoor" / "compare.json"))
    args = ap.parse_args(argv)
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no usage analytics
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    imgs = list_images(args.test)
    t = time.perf_counter()
    path = YOLO(args.best).export(format="openvino", int8=True, data=args.calib, fraction=1.0, imgsz=640)
    export_s = time.perf_counter() - t
    # Ultralytics reads an OpenVINO model from a folder whose name ends in _openvino_model.
    installed = Path(tempfile.mkdtemp()) / "installed_openvino_model"
    shutil.copytree(MODEL, installed)
    before = evaluate(yolo_predictor(str(installed)), imgs, CONSTRUCTION_PPE_MAP, spec.class_names, "installed default (YOLO26s INT8)")
    after = evaluate(yolo_predictor(path), imgs, CONSTRUCTION_PPE_MAP, spec.class_names, "fix 1: + 98 indoor frames (YOLO26s INT8)")
    table = {}
    for c in spec.class_names:
        b, a = before["per_class"][c]["ap50"], after["per_class"][c]["ap50"]
        d = round(a - b, 4)
        table[c] = {"before": b, "after": a, "change": d,
                    "verdict": "unclear" if abs(d) < UNCLEAR else ("better" if d > 0 else "worse")}
    d = round(after["map50"] - before["map50"], 4)
    table["all classes (mAP@50)"] = {"before": before["map50"], "after": after["map50"], "change": d,
                                     "verdict": "unclear" if abs(d) < UNCLEAR else ("better" if d > 0 else "worse")}
    rep = {"test_set": f"Construction-PPE val split, {len(imgs)} images, human labels (never trained or tuned on)",
           "unclear_below": UNCLEAR, "ap50": table, "before": before, "after": after,
           "new_model": str(path), "export_seconds": round(export_s, 1)}
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
