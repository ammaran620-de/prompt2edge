"""Bring the forklift photos (keremberke/forklift-object-detection, CC BY 4.0) into the training data.

  dupes    Near-duplicates (difference hash, distance <= 6) inside the new set and against the current training
           data and the 200 test images. Only hashes are compared; no test image is changed.
  convert  COCO boxes to YOLO lines in the 4 project classes (forklift -> forklift, person -> person), dropping
           every image that duplicates a test or training image. All 421 photos go to training: the project's
           own validation split stays the 80 Construction-PPE images, so scores stay comparable.
  teacher  Runs the teacher (YOLOE, training install) on converted photos (any YOLO folder, split folders allowed) and lists hard hats and vests it
           finds, plus people and forklifts with no human box: the labels the source never had. They go in only
           after the eye check.

    python scripts/forklift_import.py dupes   --new /tmp/fk --train work/human_ppe_v2 --test <construction-ppe>/images/val
    python scripts/forklift_import.py convert --new /tmp/fk --dupes results/forklift/dupes.json --out work/forklift_yolo
    python scripts/forklift_import.py teacher --data work/forklift_yolo --out results/forklift/teacher.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "forklift"
NAMES = ["person", "helmet", "vest", "forklift"]
SPLITS = ("train", "valid", "test")  # the source's own splits; valid-mini and the second valid copy are subsets


def dhash(p: Path) -> int:
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dupes(a) -> dict:
    new = [(f"new/{s}", p) for s in SPLITS for p in sorted((Path(a.new) / s).glob("*.jpg"))]
    old = [("train", p) for p in sorted((Path(a.train) / "images").rglob("*.jpg"))]
    test = [("test", p) for p in sorted(Path(a.test).glob("*.jpg"))]
    h = {id(x): dhash(x[1]) for x in new + old + test}
    pairs = []
    for i, x in enumerate(new):
        for y in new[i + 1:] + old + test:
            d = bin(h[id(x)] ^ h[id(y)]).count("1")
            if d <= a.max_dist:
                pairs.append({"a": f"{x[0]}/{x[1].name}", "b": f"{y[0]}/{y[1].name}", "distance": d})
    kinds = Counter("inside new set" if p["b"].startswith("new/") else ("with test" if p["b"].startswith("test/") else "with training")
                    for p in pairs)
    return {"what": "Near-duplicate pairs between the forklift photos and the rest (difference hash)",
            "max_distance": a.max_dist, "new_images": len(new), "pairs": len(pairs), "by_kind": dict(kinds), "list": pairs}


def convert(a) -> dict:
    dp = json.loads(Path(a.dupes).read_text())["list"]
    drop = set()
    for p in dp:  # drop the new image of any pair with test or training, and the second of a pair inside the set
        if not p["b"].startswith("new/"):
            drop.add(p["a"].split("/", 2)[2])
        else:
            drop.add(p["b"].split("/", 2)[2])
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    n, boxes = 0, Counter()
    for s in SPLITS:
        coco = json.loads((Path(a.new) / s / "_annotations.coco.json").read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by = {}
        for an in coco["annotations"]:
            by.setdefault(an["image_id"], []).append(an)
        for im in coco["images"]:
            if im["file_name"] in drop:
                continue
            w, h = im["width"], im["height"]
            lines = []
            for an in by.get(im["id"], []):
                name = cats[an["category_id"]]
                if name not in NAMES:
                    continue
                x, y, bw, bh = an["bbox"]
                lines.append(f"{NAMES.index(name)} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                boxes[name] += 1
            stem = f"forklift__{Path(im['file_name']).stem}"
            shutil.copy(Path(a.new) / s / im["file_name"], out / "images" / f"{stem}.jpg")
            (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n += 1
    return {"images": n, "dropped_as_duplicates": len(drop), "boxes": dict(boxes)}


def teacher(a) -> dict:
    from p2e.config import load_spec
    from p2e.metrics import box_iou
    from p2e.teachers import build_teacher
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    low = dataclasses.replace(spec, classes=[dataclasses.replace(c, teacher_conf=0.05) for c in spec.classes])
    t = build_teacher(low)
    conf = {"person": 0.5, "helmet": 0.3, "vest": 0.3, "forklift": 0.3}
    found, rows = Counter(), []
    data = Path(a.data)
    for p in sorted((data / "images").rglob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gb, gc = [], []
        lp = data / "labels" / p.parent.relative_to(data / "images") / f"{p.stem}.txt"
        for line in (lp.read_text() if lp.exists() else "").split("\n"):
            if line.strip():
                k, x, y, bw, bh = map(float, line.split()[:5])
                gb.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
                gc.append(int(k))
        gb, gc = np.array(gb, np.float32).reshape(-1, 4), np.array(gc)
        d = t.predict([img])[0]
        for b, c, s in zip(d.boxes, d.classes, d.scores):
            n = NAMES[c]
            if s < conf[n]:
                continue
            same = gb[gc == c] if len(gc) else gb[:0]
            if n in ("person", "forklift") and len(same) and box_iou(np.array([b]), same).max() >= 0.3:
                continue
            found[n] += 1
            rows.append({"image": p.name, "class": n, "score": round(float(s), 3), "box": [round(float(v)) for v in b]})
    return {"what": "Teacher boxes the source never labelled: every hard hat and vest, and people or forklifts with no box",
            "teacher": spec.teacher_weights, "conf": conf, "found": dict(found), "boxes": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dupes"); d.add_argument("--new", required=True); d.add_argument("--train", required=True)
    d.add_argument("--test", required=True); d.add_argument("--max-dist", type=int, default=6)
    c = sub.add_parser("convert"); c.add_argument("--new", required=True); c.add_argument("--dupes", required=True)
    c.add_argument("--out", required=True)
    t = sub.add_parser("teacher"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = {"dupes": dupes, "convert": convert, "teacher": teacher}[a.cmd](a)
    OUT.mkdir(parents=True, exist_ok=True)
    target = Path(a.out) if a.cmd == "teacher" else OUT / f"{a.cmd}.json"
    target.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("list", "boxes")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
