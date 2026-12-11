"""Turn unlabelled client images into a YOLO training set using the teacher.

No human label is read here. The only inputs are images and the spec's text
prompts. The output is a standard Ultralytics dataset plus a stats file that
records how long labelling took and what the teacher found.
"""
from __future__ import annotations

import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from p2e.config import DetectorSpec
from p2e.teachers import Detections, Teacher


def write_yolo_label(path: Path, det: Detections, w: int, h: int) -> None:
    lines = []
    for (x1, y1, x2, y2), c in zip(det.boxes, det.classes):
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        lines.append(f"{int(c)} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def autolabel(images: list[Path], spec: DetectorSpec, teacher: Teacher, out_dir: str | Path,
              val_fraction: float = 0.1, batch: int = 8, seed: int = 0) -> dict:
    """Label `images` with `teacher` and write an Ultralytics dataset to `out_dir`."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    images = list(images)
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction))) if len(images) > 1 else 0
    split_of = {p: ("val" if i < n_val else "train") for i, p in enumerate(images)}
    for s in ("train", "val"):
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    empty = 0
    started = time.perf_counter()
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        frames = [cv2.imread(str(p)) for p in chunk]
        ok = [(p, f) for p, f in zip(chunk, frames) if f is not None]
        if not ok:
            continue
        dets = teacher.predict([f for _, f in ok])
        for (p, f), d in zip(ok, dets):
            s = split_of[p]
            name = f"{p.parent.name}__{p.stem}"
            dst = out_dir / "images" / s / f"{name}{p.suffix.lower()}"
            shutil.copyfile(p, dst)
            h, w = f.shape[:2]
            write_yolo_label(out_dir / "labels" / s / f"{name}.txt", d, w, h)
            counts.update(spec.class_names[int(c)] for c in d.classes)
            empty += int(len(d) == 0)
    seconds = time.perf_counter() - started

    data = {"path": str(out_dir.resolve()), "train": "images/train", "val": "images/val",
            "names": {i: n for i, n in enumerate(spec.class_names)}}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stats = {"spec": spec.name, "teacher": teacher.name, "images": len(images), "val_images": n_val,
             "images_without_boxes": empty, "boxes_per_class": dict(counts),
             "seconds": round(seconds, 1), "images_per_second": round(len(images) / max(seconds, 1e-6), 2),
             "human_labels_used": 0}
    (out_dir / "autolabel_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
