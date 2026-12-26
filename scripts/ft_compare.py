"""Final check of the fine-tuned model: one run on the 200 test images, class by class, with 95% intervals.

The model was chosen on validation before this runs. It is exported to OpenVINO INT8 the same way as the shipped
model (calibrated on its own training images), then both are scored on the test set. A paired bootstrap over images
(2,000 resamples, as in scripts/drop_check.py) gives the interval of each change. The rule for replacing the model:
the overall score improves and no class is clearly worse (its interval lies below zero).

    python scripts/ft_compare.py --best work/train/ft_maryland/weights/best.pt --calib work/combined/data.yaml \
        --test <construction-ppe>/images/val --out results/finetune/test_compare.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL, MODEL_ACCURATE  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.datasets import CONSTRUCTION_PPE_MAP  # noqa: E402
from p2e.evaluate import evaluate, yolo_predictor  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.metrics import detection_metrics  # noqa: E402

spec_ = importlib.util.spec_from_file_location("drop_check", ROOT / "scripts" / "drop_check.py")
dc = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(dc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", choices=["default", "accurate"], default="default",
                    help="which shipped model to compare against")
    a = ap.parse_args(argv)
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    names = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml").class_names
    t = time.perf_counter()
    new_path = YOLO(a.best).export(format="openvino", int8=True, data=a.calib, fraction=1.0, imgsz=640)
    export_s = time.perf_counter() - t
    installed = Path(tempfile.mkdtemp()) / "installed_openvino_model"
    shutil.copytree(MODEL if a.baseline == "default" else MODEL_ACCURATE, installed)
    imgs = list_images(a.test)
    old_p, new_p = yolo_predictor(str(installed)), yolo_predictor(new_path)
    g, pa = dc.run(old_p, imgs, CONSTRUCTION_PPE_MAP, names)
    _, pb = dc.run(new_p, imgs, CONSTRUCTION_PPE_MAP, names)
    ma, mb = detection_metrics(g, pa, names), detection_metrics(g, pb, names)
    ci = dc.bootstrap(g, pa, pb, names)
    speed = {"installed": evaluate(old_p, imgs[:50], CONSTRUCTION_PPE_MAP, names, "installed")["ms_per_image"],
             "new": evaluate(new_p, imgs[:50], CONSTRUCTION_PPE_MAP, names, "new")["ms_per_image"]}
    clearly_worse = [c for c in names if ci[c]["verdict"] == "worse"]
    keep = mb["map50"] > ma["map50"] and not clearly_worse
    rep = {"what": __doc__.strip().splitlines()[0], "test_images": len(imgs),
           "before": f"installed {a.baseline} model (INT8)", "after": f"fine-tuned with Maryland forklifts (INT8), {a.best}",
           "ap50": {c: {"before": ma["per_class"][c]["ap50"], "after": mb["per_class"][c]["ap50"],
                        "labelled": ma["per_class"][c]["gt"], "change_interval_95": ci[c]["interval_95"],
                        "verdict": ci[c]["verdict"]} for c in names},
           "map50": {"before": ma["map50"], "after": mb["map50"], "change_interval_95": ci["all"]["interval_95"],
                     "verdict": ci["all"]["verdict"]},
           "map50_95": {"before": ma["map50_95"], "after": mb["map50_95"]},
           "cpu_ms_per_image_int8": speed, "export_seconds": round(export_s, 1), "new_model": str(new_path),
           "clearly_worse": clearly_worse, "replace_by_rule": keep}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("ap50", "map50", "cpu_ms_per_image_int8", "replace_by_rule")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
