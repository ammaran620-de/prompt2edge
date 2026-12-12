"""Curves and the train/validation check for a training run (results.csv from Ultralytics).

    python scripts/finetune_report.py --run work/train/ft_m768 --out docs/assets/finetune

Writes curves.png (losses on train and validation, validation mAP per epoch) and summary.json with the best
epoch, the last epoch, and the gap between train and validation loss at both. A validation loss that rises while
the train loss keeps falling is overfitting; both staying high with flat mAP is underfitting.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-map50", type=float, default=None, help="validation mAP@50 of the model being replaced")
    a = ap.parse_args()
    rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(Path(a.run) / "results.csv"))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = [int(r["epoch"]) for r in rows]
    tr = [r["train/box_loss"] + r["train/cls_loss"] for r in rows]
    va = [r["val/box_loss"] + r["val/cls_loss"] for r in rows]
    m50 = [r["metrics/mAP50(B)"] for r in rows]
    m5095 = [r["metrics/mAP50-95(B)"] for r in rows]
    best = max(range(len(rows)), key=lambda i: m50[i])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (l, r) = plt.subplots(1, 2, figsize=(11, 4))
    l.plot(ep, tr, "o-", label="train (box + class)")
    l.plot(ep, va, "o-", label="validation (box + class)")
    l.set_xlabel("epoch"); l.set_title("Loss"); l.legend()
    r.plot(ep, [100 * v for v in m50], "o-", label="mAP@50")
    r.plot(ep, [100 * v for v in m5095], "o-", label="mAP@50-95")
    if a.baseline_map50:
        r.axhline(100 * a.baseline_map50, ls="--", c="grey", label="model it would replace")
    r.set_xlabel("epoch"); r.set_title("Validation accuracy (%)"); r.legend()
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=120)

    summary = {
        "epochs_run": len(rows), "best_epoch": ep[best], "best_val_map50": m50[best], "best_val_map50_95": m5095[best],
        "last_val_map50": m50[-1], "baseline_val_map50": a.baseline_map50,
        "loss_gap_at_best": round(va[best] - tr[best], 4), "loss_gap_at_last": round(va[-1] - tr[-1], 4),
        "val_loss_rising_at_end": len(va) >= 3 and va[-1] > min(va) * 1.05,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
