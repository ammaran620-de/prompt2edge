"""Train the second-stage classifiers: hard hat yes or no on head crops, vest yes or no on torso crops.

Each is a small Ultralytics YOLO26n-cls model (ImageNet-pretrained, AGPL-3.0 like the rest of the stack), trained on
the crop sets from scripts/crop_dataset.py and chosen on their validation split. The test images are not used.

    python scripts/train_twostage.py --crops work/crops --out work/train --weights work/weights/yolo26n-cls.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tasks", nargs="+", default=["helmet", "vest"])
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    rep = {}
    for task in a.tasks:
        t = time.perf_counter()
        m = YOLO(a.weights)
        m.train(data=str(Path(a.crops) / task), epochs=a.epochs, imgsz=a.imgsz, batch=64, seed=0, deterministic=True,
                device="cpu", workers=4, project=a.out, name=f"cls_{task}{a.suffix}", exist_ok=True, plots=False,
                verbose=False, time=0.5, patience=a.patience, fliplr=0.5, hsv_v=0.4)
        rep[task] = {"seconds": round(time.perf_counter() - t, 1),
                     "best": str(Path(a.out) / f"cls_{task}{a.suffix}" / "weights" / "best.pt")}
        print(json.dumps({task: rep[task]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
