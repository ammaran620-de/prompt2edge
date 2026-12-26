"""Fix 1 of the accuracy work: add indoor people seen from above to the training data.

Frames come from two Intel sample videos (CC BY 4.0, docs/DATA_SOURCES.md) that are not used in any test:
store-aisle-detection (overhead shop aisle, many people) and classroom (raised indoor view). The entry hall,
corridor and worker-zone clips stay out, so the hand checks on them stay fair.

  extract  one frame per second from each video into <out>/images
  label    people boxes from the teacher model (YOLOE, needs the training install), written as YOLO labels.
           Nobody in these clips wears a hard hat or vest and there are no forklifts, so person is the only class.
  sheets   contact sheets of every labelled frame, for checking the labels by eye
  dataset  the training split of the human labels plus these frames; the validation split is unchanged

    python scripts/indoor_frames.py extract --videos work/sample-videos --out work/indoor
    python scripts/indoor_frames.py label --out work/indoor
    python scripts/indoor_frames.py sheets --out work/indoor
    python scripts/indoor_frames.py dataset --out work/indoor --human work/human_ppe --to work/human_ppe_indoor
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VIDEOS = ["store-aisle-detection.mp4", "classroom.mp4"]
EVERY_S = 1.0


def extract(args) -> dict:
    out = Path(args.out) / "images"
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(Path(args.videos) / v))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        k, t = 0, 0.0
        while t * fps < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, f = cap.read()
            if not ok:
                break
            cv2.imwrite(str(out / f"{Path(v).stem}_{k:03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            k += 1
            t += EVERY_S
        made[v] = k
    return {"frames": made}


def label(args) -> dict:
    from p2e.config import load_spec
    from p2e.teachers import build_teacher
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    person = spec.class_names.index("person")
    teacher = build_teacher(spec, "yoloe")
    thr = spec.classes[person].teacher_conf  # the person threshold chosen on held-in images
    d = Path(args.out)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    counts = {}
    for p in sorted((d / "images").glob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        det = teacher.predict([img])[0]
        keep = (det.classes == person) & (det.scores >= thr)
        lines = []
        for x1, y1, x2, y2 in det.boxes[keep]:
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (d / "labels" / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[p.name] = len(lines)
    return {"teacher_person_threshold": thr, "frames": len(counts), "people": sum(counts.values())}


def sheets(args) -> dict:
    d = Path(args.out)
    sd = d / "sheets"
    sd.mkdir(exist_ok=True)
    tiles = []
    for p in sorted((d / "images").glob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        lp = d / "labels" / f"{p.stem}.txt"
        for line in (lp.read_text().split("\n") if lp.exists() else []):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                          (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 220, 0), 3)
        img = cv2.resize(img, (480, int(480 * h / w)))
        cv2.putText(img, p.stem, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(img)
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    for k in range(0, len(tiles), 12):
        g = tiles[k:k + 12] + [np.zeros_like(tiles[0])] * (12 - len(tiles[k:k + 12]))
        cv2.imwrite(str(sd / f"sheet_{k:03d}.jpg"), np.vstack([np.hstack(g[r:r + 4]) for r in range(0, 12, 4)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 70])
    return {"sheets": len(range(0, len(tiles), 12)), "dir": str(sd)}


def dataset(args) -> dict:
    src, human, to = Path(args.out), Path(args.human), Path(args.to)
    if to.exists():
        shutil.rmtree(to)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            shutil.copytree(human / kind / split, to / kind / split)
    n = 0
    for p in sorted((src / "images").glob("*.jpg")):
        shutil.copyfile(p, to / "images" / "train" / f"indoor__{p.name}")
        shutil.copyfile(src / "labels" / f"{p.stem}.txt", to / "labels" / "train" / f"indoor__{p.stem}.txt")
        n += 1
    data = yaml.safe_load((human / "data.yaml").read_text())
    data["path"] = str(to.resolve())
    (to / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return {"train_images": len(list((to / "images" / "train").iterdir())), "added": n,
            "val_images": len(list((to / "images" / "val").iterdir()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--videos", required=True); e.add_argument("--out", required=True)
    lab = sub.add_parser("label"); lab.add_argument("--out", required=True)
    s = sub.add_parser("sheets"); s.add_argument("--out", required=True)
    d = sub.add_parser("dataset"); d.add_argument("--out", required=True); d.add_argument("--human", required=True)
    d.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    print(json.dumps({"extract": extract, "label": label, "sheets": sheets, "dataset": dataset}[args.cmd](args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
