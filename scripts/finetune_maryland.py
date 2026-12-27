"""Fine-tune the shipped default model (rebuilt weights) on the old training data plus the Maryland forklift frames.

  build  Makes work/combined from links: training = the fixed Construction-PPE training images (human_ppe_v2) and
         the Maryland training videos; validation = the 80 Construction-PPE validation images and the 3 Maryland
         validation videos. The 200 test images are not part of it.
  train  Fine-tunes from the rebuilt weights for at most 10 epochs and at most 1.8 hours (the owner's limit is 2 h),
         with a short, gentle warm-up so the starting weights are not thrown off in the first steps.
         Ultralytics keeps the epoch with the best validation score as best.pt.

    python scripts/finetune_maryland.py build --old work/human_ppe_v2 --new work/maryland_gear05 --out work/combined
    python scripts/finetune_maryland.py train --data work/combined/data.yaml --weights work/rebuilt/default_rebuilt.pt \
        --out work/train --name ft_maryland
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(a) -> dict:
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    n = {}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        k = 0
        for src in (Path(a.old), Path(a.new)):
            for p in sorted((src / "images" / split).glob("*.jpg")):
                (out / "images" / split / p.name).symlink_to(p)
                lp = src / "labels" / split / f"{p.stem}.txt"
                if lp.exists():
                    (out / "labels" / split / lp.name).symlink_to(lp)
                k += 1
        n[split] = k
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\n"
                                   "names:\n  0: person\n  1: helmet\n  2: vest\n  3: forklift\n")
    return {"images": n, "data": str(out / "data.yaml")}


def train(a) -> dict:
    from p2e.train import train_student
    extra = {}
    if a.gentle:  # second try: a smaller step size and a frozen backbone, so the old skills are kept
        extra = {"optimizer": "AdamW", "lr0": 0.0002, "freeze": 10}
    if a.teacher:  # step 4: the larger model teaches the small one while it trains on the same labelled images
        extra["distill_model"] = a.teacher
    return train_student(a.data, a.out, a.name, weights=a.weights, epochs=10, imgsz=640, batch=16, seed=0,
                         device="cpu", time=1.8, close_mosaic=3, warmup_epochs=1, warmup_bias_lr=0.001, **extra)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--old", required=True); b.add_argument("--new", required=True)
    b.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--weights", required=True)
    t.add_argument("--out", required=True); t.add_argument("--name", required=True)
    t.add_argument("--gentle", action="store_true", help="AdamW at lr 0.0002 with the first 10 layers frozen")
    t.add_argument("--teacher", help="weights of a larger model to distil from (Ultralytics distill_model)")
    a = ap.parse_args(argv)
    print(json.dumps({"build": build, "train": train}[a.cmd](a), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
