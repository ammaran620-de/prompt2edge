"""Tune the runtime thresholds of the PPE rules on held-in images only.

Uses the 80 validation images of the training split (never the 200-image test set).
For each candidate setting the rules are scored per person, and the setting with the
best mean F1 over the two rules is written to results/rule_tuning.json. The spec's
per-class `conf` and the rules' `min_overlap` are then set from that file.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2e.config import load_spec  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402
from rule_eval import score_rules  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "p2e" / "assets" / "model"))
    ap.add_argument("--val-dir", required=True, help="held-in validation images (names)")
    ap.add_argument("--labels-root", required=True, help="original dataset images dir holding those names (train split)")
    ap.add_argument("--out", default=str(ROOT / "results" / "rule_tuning.json"))
    a = ap.parse_args()
    spec = load_spec(ROOT / "configs" / "construction_ppe.yaml")
    names = [p.name for p in list_images(a.val_dir)]
    images = [Path(a.labels_root) / n.split("__", 1)[-1] for n in names]  # remapped names carry a "train__" prefix
    det = Detector(a.model, conf=0.05)
    cache: dict = {}
    pi, hi, vi = spec.index("person"), spec.index("helmet"), spec.index("vest")
    grid = itertools.product([0.3, 0.4, 0.5, 0.6], [0.1, 0.15, 0.2, 0.25, 0.35, 0.5],
                             [0.1, 0.15, 0.2, 0.25, 0.35, 0.5], [0.2, 0.3, 0.5])
    rows = []
    for pc, hc, vc, ov in grid:
        thr = [0.35] * len(spec.classes)
        thr[pi], thr[hi], thr[vi] = pc, hc, vc
        r = score_rules(images, spec, lambda f: det([f])[0], thr, {"no_helmet": ov, "no_vest": ov}, None, cache)
        f1 = (r["no_helmet"]["without_verifier"]["f1"] + r["no_vest"]["without_verifier"]["f1"]) / 2
        rows.append({"person": pc, "helmet": hc, "vest": vc, "min_overlap": ov, "mean_f1": round(f1, 4),
                     "no_helmet": r["no_helmet"]["without_verifier"], "no_vest": r["no_vest"]["without_verifier"]})
    rows.sort(key=lambda x: -x["mean_f1"])
    base = next(x for x in rows if (x["person"], x["helmet"], x["vest"], x["min_overlap"]) == (0.4, 0.35, 0.35, 0.3)) \
        if any((x["person"], x["helmet"], x["vest"], x["min_overlap"]) == (0.4, 0.35, 0.35, 0.3) for x in rows) else None
    out = {"images": len(images), "split": "held-in validation (80 images of the training split)",
           "chosen": rows[0], "top5": rows[:5], "reference_all_0.35": base}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"chosen": rows[0], "reference": base}, indent=1))


if __name__ == "__main__":
    main()
