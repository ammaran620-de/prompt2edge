"""Bring the University of Maryland forklift set (Roboflow forklift-u2ivk v1, CC BY 4.0) into the project's format.

The export holds 1,842 images, but each training frame comes three times (Roboflow copies with colour, crop or flip
changes), and its own valid and test images come from the same 16 videos as its training images. So:

  dupes    Near-duplicates (difference hash, distance <= 6) between this set and the current training data and the
           200 test images. Pairs inside the set are expected (copies and neighbouring frames) and only counted.
  convert  Keeps one copy of each frame (the one closest to the other two), maps Fork_Lift -> forklift and
           signaler -> person, drops the two material classes, and splits by video: every frame of a video goes to
           the same split, so no near-copy can cross from training to validation.

    python scripts/maryland_import.py dupes   --new /tmp/umd --train work/human_ppe_v2 --test <construction-ppe>/images/val
    python scripts/maryland_import.py convert --new /tmp/umd --out work/maryland_yolo --val-videos 3
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "maryland"
SRC = ["Fork_Lift", "material_over_sight", "material_under_sight", "signaler"]
MAP = {"Fork_Lift": 3, "signaler": 0}  # project classes: 0 person, 1 helmet, 2 vest, 3 forklift


def bits(p: Path) -> np.ndarray:
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).flatten()


def frame(p: Path) -> str:
    return re.sub(r"\.rf\..*", "", p.name)


def video(p: Path) -> str:
    return re.sub(r"-\d+_jpg$", "", frame(p))


def dupes(a) -> dict:
    new = sorted(Path(a.new).rglob("*.jpg"))
    other = [("train", p) for p in sorted((Path(a.train) / "images").rglob("*.jpg"))] + \
            [("test", p) for p in sorted(Path(a.test).glob("*.jpg"))]
    nb = np.stack([bits(p) for p in new])
    ob = np.stack([bits(p) for _, p in other])
    pairs = []
    for i, p in enumerate(new):
        d = (ob != nb[i]).sum(1)
        for j in np.where(d <= a.max_dist)[0]:
            pairs.append({"new": p.name, "other": f"{other[j][0]}/{other[j][1].name}", "distance": int(d[j])})
    inside = int(sum(((nb[i + 1:] != nb[i]).sum(1) <= a.max_dist).sum() for i in range(len(new))))
    return {"what": "Near-duplicates between the Maryland set and the current training data and test set",
            "max_distance": a.max_dist, "new_images": len(new), "pairs_with_train_or_test": len(pairs),
            "with_test": sum(p["other"].startswith("test/") for p in pairs), "pairs_inside_set": inside, "list": pairs}


def convert(a) -> dict:
    new = Path(a.new)
    groups = defaultdict(list)
    for p in sorted(new.rglob("images/*.jpg")):
        groups[frame(p)].append(p)
    keep = {}
    for f, ps in groups.items():
        if len(ps) == 1:
            keep[f] = ps[0]
            continue
        b = [bits(p) for p in ps]
        keep[f] = ps[int(np.argmin([sum(int((x != y).sum()) for y in b) for x in b]))]
    vids = sorted({video(p) for p in keep.values()})
    val = set(random.Random(0).sample(vids, a.val_videos))
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    boxes, imgs = {"train": Counter(), "val": Counter()}, Counter()
    for f, p in sorted(keep.items()):
        split = "val" if video(p) in val else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        lp = p.parent.parent / "labels" / f"{p.stem}.txt"
        lines = []
        for line in (lp.read_text().split("\n") if lp.exists() else []):
            if line.strip():
                k, *rest = line.split()
                name = SRC[int(k)]
                if name in MAP:
                    lines.append(" ".join([str(MAP[name])] + rest[:4]))
                    boxes[split][name] += 1
        stem = f"umd__{p.stem}"
        shutil.copy(p, out / "images" / split / f"{stem}.jpg")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        imgs[split] += 1
    return {"frames_kept": len(keep), "copies_dropped": sum(len(v) for v in groups.values()) - len(keep),
            "videos": len(vids), "validation_videos": sorted(val), "images": dict(imgs),
            "boxes": {k: dict(v) for k, v in boxes.items()},
            "dropped_classes": ["material_over_sight", "material_under_sight"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dupes"); d.add_argument("--new", required=True); d.add_argument("--train", required=True)
    d.add_argument("--test", required=True); d.add_argument("--max-dist", type=int, default=6)
    c = sub.add_parser("convert"); c.add_argument("--new", required=True); c.add_argument("--out", required=True)
    c.add_argument("--val-videos", type=int, default=3)
    a = ap.parse_args(argv)
    rep = {"dupes": dupes, "convert": convert}[a.cmd](a)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.cmd}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "list"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
