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
    python scripts/maryland_import.py gear --data work/maryland_yolo --out work/maryland_gear --sheets work/gear_sheets --conf 0.05
    python scripts/maryland_import.py complete --data work/maryland_gear

  gear     Every signaller wears a hard hat and a vest that the source never labelled. For each labelled person the
           teacher (YOLOE, training install) looks at an enlarged crop of that person and adds the best hard hat in
           the top part of the crop and the best vest in the middle part. The result goes to a new folder; `--sheets`
           draws every person with what was added, for the eye check.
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
MAP = {"Fork_Lift": 3, "signaler": 0}
NAMES_P = ["person", "helmet", "vest", "forklift"]  # project classes: 0 person, 1 helmet, 2 vest, 3 forklift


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


def gear(a) -> dict:
    import dataclasses
    sys.path.insert(0, str(ROOT))
    from p2e.config import load_spec
    from p2e.teachers import build_teacher
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    low = dataclasses.replace(spec, classes=[dataclasses.replace(c, teacher_conf=0.05) for c in spec.classes])
    t = build_teacher(low)
    src, out = Path(a.data), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    added, people, tiles, rows = Counter(), 0, [], []
    for lp in sorted((out / "labels").rglob("*.txt")):
        img = cv2.imread(str(out / "images" / lp.parent.name / f"{lp.stem}.jpg"))
        h, w = img.shape[:2]
        lines = [l for l in lp.read_text().split("\n") if l.strip()]
        new = []
        for l in lines:
            k, x, y, bw, bh = map(float, l.split())
            if int(k) != 0:
                continue
            people += 1
            x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
            mx, my = 0.25 * (x2 - x1), 0.08 * (y2 - y1)
            cx1, cy1, cx2, cy2 = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            sc = max(1.0, 480 / crop.shape[0])
            big = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            d = t.predict([big])[0]
            got = {}
            for b, c, s in zip(d.boxes, d.classes, d.scores):
                n = NAMES_P[c]
                if n not in ("helmet", "vest") or s < a.conf:
                    continue
                bx = b / sc + np.array([cx1, cy1, cx1, cy1])
                cyb = (bx[1] + bx[3]) / 2
                rel = (cyb - y1) / max(y2 - y1, 1)
                if n == "helmet" and not (-0.1 <= rel <= 0.3):
                    continue
                if n == "vest" and not (0.15 <= rel <= 0.75):
                    continue
                if n not in got or s > got[n][1]:
                    got[n] = (bx, float(s))
            for n, (bx, s) in got.items():
                new.append(f"{NAMES_P.index(n)} {(bx[0] + bx[2]) / 2 / w:.6f} {(bx[1] + bx[3]) / 2 / h:.6f} "
                           f"{(bx[2] - bx[0]) / w:.6f} {(bx[3] - bx[1]) / h:.6f}")
                added[n] += 1
            rows.append({"image": lp.stem, "person": [round(v) for v in (x1, y1, x2, y2)],
                         "added": {n: round(s, 3) for n, (_, s) in got.items()}})
            if a.sheets:
                tile = crop.copy()
                for n, (bx, s) in got.items():
                    col = (255, 255, 255) if n == "helmet" else (0, 0, 255)
                    cv2.rectangle(tile, (int(bx[0] - cx1), int(bx[1] - cy1)), (int(bx[2] - cx1), int(bx[3] - cy1)), col, 1)
                tile = cv2.resize(tile, (90, 150))
                cv2.putText(tile, f"{len(tiles)} {''.join(n[0] for n in got) or '-'}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                tiles.append(tile)
        if new:
            lp.write_text("\n".join(lines + new) + "\n")
    if a.sheets:
        sd = Path(a.sheets)
        sd.mkdir(parents=True, exist_ok=True)
        for k in range(0, len(tiles), 96):
            g = tiles[k:k + 96] + [np.zeros_like(tiles[0])] * (96 - len(tiles[k:k + 96]))
            cv2.imwrite(str(sd / f"gear_{k:04d}.jpg"), np.vstack([np.hstack(g[r * 16:r * 16 + 16]) for r in range(6)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"what": "Hard hats and vests added to the Maryland signallers by the teacher, from enlarged person crops",
            "teacher": spec.teacher_weights, "min_score": a.conf, "people": people, "added": dict(added),
            "people_without_hat": people - added["helmet"], "people_without_vest": people - added["vest"], "rows": rows}


def complete(a) -> dict:
    """Keep only frames where every labelled person got both a hard hat and a vest, and where the full-image teacher
    scan (results/maryland/teacher.json) found no unlabelled person, such as a driver in the cab."""
    rows = json.loads((OUT / "gear.json").read_text())["rows"]
    bad = {r["image"] for r in rows if not {"helmet", "vest"} <= set(r["added"])}
    tp = OUT / "teacher.json"
    if tp.exists():
        bad |= {Path(b["image"]).stem for b in json.loads(tp.read_text())["boxes"] if b["class"] == "person"}
    data = Path(a.data)
    gone = Counter()
    for split in ("train", "val"):
        for p in sorted((data / "images" / split).glob("*.jpg")):
            if p.stem in bad:
                p.unlink()
                (data / "labels" / split / f"{p.stem}.txt").unlink(missing_ok=True)
                gone[split] += 1
    left = {s: len(list((data / "images" / s).glob("*.jpg"))) for s in ("train", "val")}
    boxes = {s: Counter() for s in left}
    for s in left:
        for lp in (data / "labels" / s).glob("*.txt"):
            boxes[s].update(NAMES_P[int(l.split()[0])] for l in lp.read_text().split("\n") if l.strip())
    start = json.loads((OUT / "convert.json").read_text())["images"]
    return {"what": "Frames dropped because a person in them lacks a hard hat or vest label, or is not labelled at all",
            "dropped": {s: start[s] - left[s] for s in left},
            "frames_left": left, "boxes_left": {s: dict(v) for s, v in boxes.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dupes"); d.add_argument("--new", required=True); d.add_argument("--train", required=True)
    d.add_argument("--test", required=True); d.add_argument("--max-dist", type=int, default=6)
    c = sub.add_parser("convert"); c.add_argument("--new", required=True); c.add_argument("--out", required=True)
    c.add_argument("--val-videos", type=int, default=3)
    g = sub.add_parser("gear"); g.add_argument("--data", required=True); g.add_argument("--out", required=True)
    g.add_argument("--sheets"); g.add_argument("--conf", type=float, default=0.2)
    k = sub.add_parser("complete"); k.add_argument("--data", required=True)
    a = ap.parse_args(argv)
    rep = {"dupes": dupes, "convert": convert, "gear": gear, "complete": complete}[a.cmd](a)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.cmd}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("list", "rows")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
