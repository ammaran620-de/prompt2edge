"""Pick the smallest person size the PPE rules judge, on held-in images only.

People below `min_subject_height` (share of frame height) are shown but not judged: a hard hat on a
figure 20 pixels tall cannot be checked reliably. Scored on the 80 validation images of the training
split, never the 200-image test set; labelled violators below the cut still count as missed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2e.config import load_spec  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402
from p2e.runtime.verifier import CropVerifier  # noqa: E402
from rule_eval import score_rules  # noqa: E402

CUTS = [0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="accurate", help="builtin or accurate")
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--labels-root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sub = "model_accurate" if a.model == "accurate" else "model"
    spec = load_spec(ROOT / "p2e" / "assets" / ("ppe_accurate.yaml" if a.model == "accurate" else "ppe.yaml"))
    names = [p.name for p in list_images(a.val_dir)]
    images = [Path(a.labels_root) / n.split("__", 1)[-1] for n in names]
    thr = spec.thresholds(0.35)
    det = Detector(ROOT / "p2e" / "assets" / sub, conf=min(thr))
    ver = CropVerifier(det, spec)
    ov = {r.name: float(r.params.get("min_overlap", 0.3)) for r in spec.rules if r.kind == "missing_item"}
    cache: dict = {}
    rows = []
    for cut in CUTS:
        r = score_rules(images, spec, lambda f: det([f])[0], thr, ov, ver, cache, min_height=cut)
        w = {k: v["with_verifier"] for k, v in r.items()}
        tp = sum(v["tp"] for v in w.values()); fa = sum(v["false_alarms"] for v in w.values())
        fn = sum(v["fn"] for v in w.values())
        prec, rec = tp / max(tp + fa, 1), tp / max(tp + fn, 1)
        rows.append({"min_subject_height": cut, "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4), "tp": tp, "false_alarms": fa, "fn": fn})
        print(rows[-1], flush=True)
    best = max(rows, key=lambda x: (x["f1"], x["min_subject_height"]))
    out = {"model": a.model, "split": "held-in validation (80 images of the training split)", "images": len(images),
           "chosen": best, "rows": rows}
    Path(a.out or ROOT / "results" / f"min_height_{a.model}.json").write_text(json.dumps(out, indent=2))
    print("chosen", best)


if __name__ == "__main__":
    main()
