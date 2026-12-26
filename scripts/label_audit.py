"""Check the training labels before more training.

  missing  Runs the teacher model (YOLOE, training install) on the training and validation images and lists every
           confident teacher box that matches no human label of the same class. Each one is a possibly missing
           label, to be checked by eye. The 200 test images are not read.
  sheets   Crops of the flagged boxes, for that eye check.
  dupes    Near-duplicate images across train, validation and test (difference hash, Hamming distance <= 6).
           Only file names and hashes are compared; no test image is changed.

    python scripts/label_audit.py missing --human work/human_ppe --out results/labels/missing.json
    python scripts/label_audit.py sheets --human work/human_ppe --flags results/labels/missing.json --out work/label_sheets
    python scripts/label_audit.py dupes --data <construction-ppe> --out results/labels/dupes.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.config import load_spec  # noqa: E402
from p2e.metrics import box_iou  # noqa: E402

FLAG_CONF = {"person": 0.6, "helmet": 0.3, "vest": 0.3, "forklift": 0.3}
MATCH_IOU = 0.3


def yolo_boxes(lp: Path, w: int, h: int):
    b, c = [], []
    for line in lp.read_text().split("\n") if lp.exists() else []:
        if line.strip():
            k, x, y, bw, bh = line.split()[:5]
            x, y, bw, bh = map(float, (x, y, bw, bh))
            b.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
            c.append(int(k))
    return np.array(b, np.float32).reshape(-1, 4), np.array(c, np.int64)


def missing(args) -> dict:
    from p2e.teachers import build_teacher
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    names = spec.class_names
    low = dataclasses.replace(spec, classes=[dataclasses.replace(c, teacher_conf=0.05) for c in spec.classes])
    teacher = build_teacher(low)
    human = Path(args.human)
    flags, per = [], {s: Counter() for s in ("train", "val")}
    labelled = {s: Counter() for s in ("train", "val")}
    for split in ("train", "val"):
        for p in sorted((human / "images" / split).iterdir()):
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gb, gc = yolo_boxes(human / "labels" / split / f"{p.stem}.txt", w, h)
            labelled[split].update(names[k] for k in gc)
            d = teacher.predict([img])[0]
            for b, c, s in zip(d.boxes, d.classes, d.scores):
                n = names[c]
                if s < FLAG_CONF[n]:
                    continue
                same = gb[gc == c]
                if len(same) and box_iou(np.array([b]), same).max() >= MATCH_IOU:
                    continue
                per[split][n] += 1
                flags.append({"split": split, "image": p.name, "class": n, "score": round(float(s), 3),
                              "box": [round(float(v)) for v in b]})
    rep = {"what": "Confident teacher boxes with no human label of the same class (possible missing labels)",
           "teacher": spec.teacher_weights, "flag_conf": FLAG_CONF, "match_iou": MATCH_IOU,
           "labelled": {s: dict(v) for s, v in labelled.items()}, "flagged": {s: dict(v) for s, v in per.items()},
           "flags": flags}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    return {k: v for k, v in rep.items() if k != "flags"}


def sheets(args) -> dict:
    flags = json.loads(Path(args.flags).read_text())["flags"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by = {}
    for i, f in enumerate(flags):
        by.setdefault(f["class"], []).append((i, f))
    made = {}
    for cls, items in by.items():
        tiles = []
        for i, f in items:
            img = cv2.imread(str(Path(args.human) / "images" / f["split"] / f["image"]))
            H, W = img.shape[:2]
            x1, y1, x2, y2 = f["box"]
            pad = max(40, (x2 - x1) // 2)
            X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
            crop = img[Y1:Y2, X1:X2].copy()
            cv2.rectangle(crop, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 2)
            crop = cv2.resize(crop, (240, 240))
            cv2.putText(crop, f"#{i} {f['score']:.2f}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(crop)
        for k in range(0, len(tiles), 30):
            g = tiles[k:k + 30] + [np.zeros_like(tiles[0])] * (30 - len(tiles[k:k + 30]))
            cv2.imwrite(str(out / f"{cls}_{k:03d}.jpg"), np.vstack([np.hstack(g[r:r + 6]) for r in range(0, 30, 6)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 75])
        made[cls] = len(tiles)
    return made


def dhash(p: Path) -> int:
    g = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dupes(args) -> dict:
    data = Path(args.data)
    items = [(s, p, dhash(p)) for s in ("train", "val") for p in sorted((data / "images" / s).iterdir())]
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            d = bin(items[i][2] ^ items[j][2]).count("1")
            if d <= args.max_dist:
                pairs.append({"a": f"{items[i][0]}/{items[i][1].name}", "b": f"{items[j][0]}/{items[j][1].name}",
                              "distance": d})
    cross = [p for p in pairs if p["a"].split("/")[0] != p["b"].split("/")[0]]
    rep = {"what": "Near-duplicate image pairs (difference hash)", "max_distance": args.max_dist,
           "note": "In the dataset, 'val' is the 200-image test set. The internal validation split is part of 'train'.",
           "pairs": len(pairs), "pairs_train_test": len(cross), "list": pairs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    return {k: v for k, v in rep.items() if k != "list"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("missing"); m.add_argument("--human", required=True); m.add_argument("--out", required=True)
    s = sub.add_parser("sheets"); s.add_argument("--human", required=True); s.add_argument("--flags", required=True)
    s.add_argument("--out", required=True)
    d = sub.add_parser("dupes"); d.add_argument("--data", required=True); d.add_argument("--out", required=True)
    d.add_argument("--max-dist", type=int, default=6)
    args = ap.parse_args(argv)
    print(json.dumps({"missing": missing, "sheets": sheets, "dupes": dupes}[args.cmd](args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
