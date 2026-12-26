"""Why does the detector miss? Sort every miss by cause and count them.

Two sources, neither of them the 200 test images:

  images  The 80 validation images split off the training set (same split as training: seed 0, 10%).
          Every labelled person, hard hat, vest and forklift is matched to the detector's boxes at the
          installed thresholds. Each unmatched label is a miss and gets tags measured from the image:
            small    the box is smaller than 32 x 32 px at the model's 640 px input (COCO "small")
            dark     mean brightness of the box below 70 of 255 (dark clothing or dark lighting)
            blocked  at least 30% of the box is covered by another labelled person, or it touches the image edge
            motion   the box is blurred (variance of the Laplacian below 50)
            weak     the detector did find it, but with a score below the installed threshold
          A miss can carry several tags. "none" means no tag applies.

  videos  The entry hall and corridor clips. People there have no labelled boxes, so the counts come from a
          hand check (results/misses/video_hand_check.json): every second of video, each visible person is
          marked found or missed, and each miss gets the cause seen by eye. `sheets` draws the frames used.

    python scripts/miss_analysis.py images --data <construction-ppe dir>
    python scripts/miss_analysis.py sheets --out work/miss_sheets
    python scripts/miss_analysis.py videos
    python scripts/miss_analysis.py falsealarms --data <construction-ppe dir> --sheets work/fa_sheets

  falsealarms  The other kind of mistake on the same 80 validation images: boxes at the installed thresholds
          that match no label. Each gets one tag:
            loose      overlaps a label of the same class, but under IoU 0.5 (box drawn too big or too small)
            duplicate  a second box on a label that another box already matched
            unlabelled no label of that class nearby: a look-alike or a missing label, told apart by eye
          `--sheets` saves crops of the unlabelled ones and of the misses tagged "none" or "blocked" for that check.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import resolve  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.datasets import CONSTRUCTION_PPE_MAP, read_yolo_labels  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.metrics import box_iou  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402

OUT = ROOT / "results" / "misses"
SMALL_PX, DARK, BLUR, BLOCKED = 32, 70, 50, 0.30
TAGS = ["small", "dark", "blocked", "motion", "weak", "none"]


def internal_val(data: Path, val_fraction: float = 0.1, seed: int = 0) -> list[Path]:
    """The validation images of the training run (same rule as p2e.datasets.remap_dataset)."""
    images = list_images(data / "images" / "train")
    random.Random(seed).shuffle(images)
    return images[:max(1, int(round(len(images) * val_fraction)))]


def covered(box, others, skip_wearer: bool = False) -> float:
    """Largest share of `box` covered by one of `others`. For a hard hat, vest or forklift the person box that
    holds it most is its wearer or driver, not something in the way, so it is left out."""
    if not len(others):
        return 0.0
    x1 = np.maximum(box[0], others[:, 0]); y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2]); y2 = np.minimum(box[3], others[:, 3])
    inter = np.sort(np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None))[::-1]
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
    if skip_wearer:
        inter = inter[1:]
    return float(inter[0] / area) if len(inter) else 0.0


def tag_miss(img, gray, box, cls, gt_b, gt_c, person, low_b, low_c, low_s, scale) -> list[str]:
    h, w = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    tags = []
    if (box[2] - box[0]) * (box[3] - box[1]) * scale * scale < SMALL_PX ** 2:
        tags.append("small")
    crop = gray[y1:y2, x1:x2]
    if crop.size and crop.mean() < DARK:
        tags.append("dark")
    others = gt_b[(gt_c == person)]
    others = others[np.any(np.abs(others - box) > 0.5, axis=1)]
    if covered(box, others, skip_wearer=cls != person) >= BLOCKED or x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
        tags.append("blocked")
    if crop.size >= 16 and cv2.Laplacian(crop, cv2.CV_64F).var() < BLUR:
        tags.append("motion")
    same = low_c == cls
    if same.any() and box_iou(np.array([box]), low_b[same]).max() >= 0.5:
        tags.append("weak")
    return tags or ["none"]


def images(args) -> dict:
    spec = load_spec(args.spec or resolve(args.model, "spec"))
    names = spec.class_names
    thr = np.array(spec.thresholds(0.25))
    det = Detector(resolve(args.model, "model"), imgsz=640, conf=0.05)
    person = names.index("person")
    found, missed, tags = Counter(), Counter(), {n: Counter() for n in names}
    rows = []
    for p in internal_val(Path(args.data)):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        scale = 640 / max(h, w)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gt_b, gt_c = read_yolo_labels(p, CONSTRUCTION_PPE_MAP, names, (w, h))
        d = det([img])[0]
        keep = d.scores >= thr[d.classes]
        hi_b, hi_c = d.boxes[keep], d.classes[keep]
        low_b, low_c, low_s = d.boxes[~keep], d.classes[~keep], d.scores[~keep]
        used = np.zeros(len(hi_b), bool)
        for b, c in zip(gt_b, gt_c):
            cand = np.where((hi_c == c) & ~used)[0]
            if len(cand):
                ious = box_iou(np.array([b]), hi_b[cand])[0]
                j = int(ious.argmax())
                if ious[j] >= 0.5:
                    used[cand[j]] = True
                    found[names[c]] += 1
                    continue
            t = tag_miss(img, gray, b, c, gt_b, gt_c, person, low_b, low_c, low_s, scale)
            missed[names[c]] += 1
            tags[names[c]].update(t)
            rows.append({"image": p.name, "class": names[c], "box": [round(float(v)) for v in b], "tags": t})
    per_class = {n: {"labelled": found[n] + missed[n], "found": found[n], "missed": missed[n],
                     "missed_by_tag": {k: tags[n][k] for k in TAGS if tags[n][k]}} for n in names}
    return {"what": "Detector misses on the 80 training-split validation images, installed model and thresholds",
            "model": args.model, "thresholds": dict(zip(names, thr.round(2).tolist())),
            "tag_rules": {"small": f"box area under {SMALL_PX} x {SMALL_PX} px at 640 input", "dark": f"mean brightness < {DARK}/255",
                          "blocked": f">= {int(BLOCKED * 100)}% covered by another person (not its own wearer), or cut by the image edge",
                          "motion": f"Laplacian variance < {BLUR}", "weak": "found below the installed threshold (IoU >= 0.5)"},
            "images": len(internal_val(Path(args.data))), "per_class": per_class, "misses": rows}


def falsealarms(args) -> dict:
    spec = load_spec(args.spec or resolve(args.model, "spec"))
    names = spec.class_names
    thr = np.array(spec.thresholds(0.25))
    det = Detector(resolve(args.model, "model"), imgsz=640, conf=0.05)
    counts = {n: Counter() for n in names}
    rows, crops = [], []
    for p in internal_val(Path(args.data)):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt_b, gt_c = read_yolo_labels(p, CONSTRUCTION_PPE_MAP, names, (w, h))
        d = det([img])[0]
        keep = d.scores >= thr[d.classes]
        order = np.argsort(-d.scores[keep])
        hb, hc, hs = d.boxes[keep][order], d.classes[keep][order], d.scores[keep][order]
        taken = np.zeros(len(gt_b), bool)
        for b, c, sc in zip(hb, hc, hs):
            same = np.where(gt_c == c)[0]
            ious = box_iou(np.array([b]), gt_b[same])[0] if len(same) else np.zeros(0)
            free = [k for k, i in enumerate(same) if not taken[i]]
            if free and ious[free].max() >= 0.5:
                taken[same[free[int(np.argmax(ious[free]))]]] = True
                continue
            if len(ious) and ious.max() >= 0.5:
                tag = "duplicate"
            elif len(ious) and ious.max() >= 0.1:
                tag = "loose"
            else:
                tag = "unlabelled"
            counts[names[c]][tag] += 1
            row = {"image": p.name, "class": names[c], "score": round(float(sc), 3), "box": [round(float(v)) for v in b], "tag": tag}
            rows.append(row)
            if tag == "unlabelled":
                crops.append((img, b, f"FA {names[c]} {sc:.2f}"))
    if args.sheets:
        miss = json.loads((OUT / "images_builtin.json").read_text())["misses"]
        byname = {p.name: p for p in internal_val(Path(args.data))}
        for m in miss:
            if set(m["tags"]) & {"none", "blocked"} or m["class"] == "forklift":
                crops.append((cv2.imread(str(byname[m["image"]])), np.array(m["box"], float), f"MISS {m['class']}"))
        out = Path(args.sheets)
        out.mkdir(parents=True, exist_ok=True)
        tiles = []
        for img, b, label in crops:
            h, w = img.shape[:2]
            bw, bh = b[2] - b[0], b[3] - b[1]
            x1, y1 = int(max(0, b[0] - bw)), int(max(0, b[1] - bh))
            x2, y2 = int(min(w, b[2] + bw)), int(min(h, b[3] + bh))
            t = img[y1:y2, x1:x2].copy()
            cv2.rectangle(t, (int(b[0]) - x1, int(b[1]) - y1), (int(b[2]) - x1, int(b[3]) - y1), (0, 140, 255), 2)
            t = cv2.resize(t, (240, 240))
            cv2.rectangle(t, (0, 0), (240, 22), (0, 0, 0), -1)
            cv2.putText(t, f"{len(tiles)} {label}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(t)
        for k in range(0, len(tiles), 24):
            g = tiles[k:k + 24] + [np.zeros_like(tiles[0])] * (24 - len(tiles[k:k + 24]))
            cv2.imwrite(str(out / f"sheet_{k:03d}.jpg"), np.vstack([np.hstack(g[r * 6:r * 6 + 6]) for r in range(4)]),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {"what": "Boxes at the installed thresholds that match no label, on the 80 training-split validation images",
            "model": args.model, "thresholds": dict(zip(names, thr.round(2).tolist())),
            "per_class": {n: dict(counts[n]) for n in names}, "false_alarms": rows}


def summary(_args) -> dict:
    """One table of every validation mistake by cause, from the files the other commands and the eye check wrote."""
    miss = json.loads((OUT / "images_builtin.json").read_text())
    fa = json.loads((OUT / "false_alarms_builtin.json").read_text())
    eye = json.loads((OUT / "false_alarms_by_eye.json").read_text())
    order = ["small", "blocked", "dark", "motion", "weak", "none"]  # first tag that applies is the main cause
    misses = {n: Counter() for n in miss["per_class"]}
    for m in miss["misses"]:
        misses[m["class"]][next(t for t in order if t in m["tags"])] += 1
    wrong_label = sum(1 for v in eye["misses"].values() if v[1].startswith("wrong label"))
    alarms = {n: Counter() for n in miss["per_class"]}
    unl = [r for r in fa["false_alarms"] if r["tag"] == "unlabelled"]
    for i, r in enumerate(unl):
        note = eye["false_alarms"][str(i)][1]
        alarms[r["class"]]["missing label" if note.startswith("missing label") else "look-alike"] += 1
    for r in fa["false_alarms"]:
        if r["tag"] != "unlabelled":
            alarms[r["class"]][r["tag"]] += 1
    return {"what": "Every mistake of the installed model on the 80 training-split validation images, by main cause",
            "misses_by_main_cause": {n: dict(v) for n, v in misses.items()},
            "misses_total": sum(sum(v.values()) for v in misses.values()),
            "misses_wrong_label_by_eye": wrong_label,
            "false_alarms_by_cause": {n: dict(v) for n, v in alarms.items()},
            "false_alarms_total": sum(sum(v.values()) for v in alarms.values()),
            "main_cause_order": order}


def sheets(args) -> dict:
    """Frames every second with the installed detector's boxes, for the hand check of the videos."""
    spec = load_spec(args.spec or resolve(args.model, "spec"))
    thr = np.array(spec.thresholds(0.25))
    person = spec.class_names.index("person")
    det = Detector(resolve(args.model, "model"), imgsz=640, conf=0.1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for name in args.videos.split(","):
        cap = cv2.VideoCapture(str(ROOT / "docs" / "demo" / "media" / f"{name}.mp4"))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tiles, t = [], 0
        while t * fps < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, f = cap.read()
            if not ok:
                break
            d = det([f])[0]
            for b, c, s in zip(d.boxes, d.classes, d.scores):
                if c != person:
                    continue
                strong = s >= thr[person]
                cv2.rectangle(f, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]),
                              (0, 220, 0) if strong else (0, 160, 255), 2 if strong else 1)
                cv2.putText(f, f"{s:.2f}", (int(b[0]), int(b[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            f = cv2.resize(f, (640, int(640 * f.shape[0] / f.shape[1])))
            cv2.putText(f, f"{name} {t} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            tiles.append(f)
            t += 1
        for k in range(0, len(tiles), 6):
            group = tiles[k:k + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[k:k + 6]))
            sheet = np.vstack([np.hstack(group[r * 2:r * 2 + 2]) for r in range(3)])
            cv2.imwrite(str(out / f"{name}_{k:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        made[name] = len(tiles)
    return {"frames": made, "out": str(out), "legend": "green: found at the installed threshold; orange: found below it"}


def videos(_args) -> dict:
    hand = json.loads(Path(_args.hand).read_text())
    rep = {}
    for name, v in hand["videos"].items():
        seen = found = weak = 0
        causes, only = Counter(), Counter()
        for p in v["people"]:
            for s in p["seconds"]:
                seen += 1
                if s.get("found"):
                    found += 1
                    continue
                weak += bool(s.get("weak"))
                c = s.get("causes", ["unclear"])
                causes.update(c)
                if len(c) == 1:
                    only.update(c)
        rep[name] = {"person_seconds_visible": seen, "found": found, "missed": seen - found,
                     "missed_but_boxed_below_threshold": weak, "missed_by_cause": dict(causes.most_common()),
                     "missed_with_only_this_cause": dict(only.most_common())}
    return {"what": "Person misses on recorded videos, from the hand check", "method": hand["method"], "videos": rep}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("images")
    a.add_argument("--data", required=True)
    a.add_argument("--model", default="builtin")
    a.add_argument("--spec", help="spec file, for a model given as a folder")
    s = sub.add_parser("sheets")
    s.add_argument("--out", default=str(ROOT / "work" / "miss_sheets"))
    s.add_argument("--model", default="builtin")
    s.add_argument("--spec", help="spec file, for a model given as a folder")
    s.add_argument("--videos", default="hall,corridor")
    v = sub.add_parser("videos")
    v.add_argument("--hand", default=str(OUT / "video_hand_check.json"))
    v.add_argument("--out", default=str(OUT / "videos.json"))
    f = sub.add_parser("falsealarms")
    f.add_argument("--data", required=True)
    f.add_argument("--model", default="builtin")
    f.add_argument("--spec", help="spec file, for a model given as a folder")
    f.add_argument("--sheets", help="folder for crops to check by eye")
    sub.add_parser("summary")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"images": images, "sheets": sheets, "videos": videos, "falsealarms": falsealarms, "summary": summary}[args.cmd](args)
    if args.cmd == "summary":
        (OUT / "val_mistakes_by_cause.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "falsealarms":
        (OUT / "false_alarms_builtin.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({k: v for k, v in rep.items() if k != "false_alarms"}, indent=2))
    elif args.cmd != "sheets":
        model = getattr(args, "model", "builtin")
        tag = model if model in ("builtin", "accurate") else Path(model).parent.parent.name or "model"
        target = OUT / f"images_{tag}.json" if args.cmd == "images" else Path(args.out)
        target.write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({k: v for k, v in rep.items() if k != "misses"}, indent=2))
    else:
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
