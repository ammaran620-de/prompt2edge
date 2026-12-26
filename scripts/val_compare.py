"""Score models on validation images only (never the test set), class by class.

Used to check the rebuilt weights against the shipped model, and to choose between fine-tuned models.
Labels are read in the project's 4-class YOLO format.

    python scripts/val_compare.py --val work/human_ppe_v2/images/val --models installed work/rebuilt/default_rebuilt.pt \
        --out results/rebuild/val_check.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.evaluate import evaluate, yolo_predictor  # noqa: E402
from p2e.frames import list_images  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", required=True, nargs="+", help="one or more validation image folders")
    ap.add_argument("--models", required=True, nargs="+", help="'installed' or a model path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    names = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml").class_names
    ident = {i: n for i, n in enumerate(names)}
    rep = {"what": "Validation scores (the 200 test images are not used)", "val": a.val, "results": {}}
    for m in a.models:
        path = m
        if m == "installed":
            path = Path(tempfile.mkdtemp()) / "installed_openvino_model"
            shutil.copytree(MODEL, path)
        for folder in a.val:
            r = evaluate(yolo_predictor(str(path)), list_images(folder), ident, names, m)
            rep["results"].setdefault(m, {})[folder] = {"map50": r["map50"],
                                                         "per_class": {c: v["ap50"] for c, v in r["per_class"].items()},
                                                         "labelled": {c: v["gt"] for c, v in r["per_class"].items()}}
            print(m, folder, r["map50"], {c: v["ap50"] for c, v in r["per_class"].items()}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
