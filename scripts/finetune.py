"""Fine-tune (or train from pretrained COCO weights) the site-safety model at a larger input size, with a checkpoint after every epoch.

    python scripts/finetune.py                 # start
    python scripts/finetune.py --resume        # carry on from the last saved epoch after a stop

Starts from the accurate model's own weights (YOLO26m, 640 px) and trains on the same training split at 768 px,
so small hard hats get more pixels. Guards against over- and underfitting:
  - validation on the held-in validation split after every epoch, early stop after --patience epochs without gain;
  - low learning rate with cosine decay, because the weights are already trained;
  - same augmentation as the original run, mosaic switched off for the last epochs;
  - best.pt (highest validation score) and last.pt kept, plus epochN.pt every epoch for resuming or rollback.
The test split is never used here. Curves and the train/validation gap: scripts/finetune_report.py.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("P2E_WORK", ROOT / "work"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(WORK / "train/edge_human_m/weights/best.pt"))
    ap.add_argument("--data", default=str(WORK / "human_ppe/data.yaml"))
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)  # 768 px at batch 8 needs over 12 GB RAM; gradients still accumulate to 64
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--name", default="ft_m768")
    ap.add_argument("--warmup", type=float, default=0.5, help="warm-up epochs (use 3 when starting from COCO weights)")
    ap.add_argument("--close-mosaic", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    run = WORK / "train" / a.name
    t0 = time.time()
    if a.resume:
        YOLO(str(run / "weights/last.pt")).train(resume=True)
    else:
        YOLO(a.weights).train(
            data=a.data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch, device="cpu", workers=2,
            optimizer="SGD", lr0=a.lr0, lrf=0.1, cos_lr=True, warmup_epochs=a.warmup, momentum=0.937, weight_decay=5e-4,
            mosaic=1.0, close_mosaic=a.close_mosaic, scale=0.5, fliplr=0.5, degrees=0.0, mixup=0.0,
            save_period=1, seed=0, deterministic=True, project=str(WORK / "train"), name=a.name, exist_ok=True,
            plots=True, amp=True)
    (run / "p2e_finetune.json").write_text(json.dumps({
        "init_weights": a.weights, "data": a.data, "imgsz": a.imgsz, "epochs": a.epochs, "patience": a.patience,
        "lr0": a.lr0, "resumed": a.resume, "seconds_this_session": round(time.time() - t0, 1)}, indent=2))


if __name__ == "__main__":
    main()
