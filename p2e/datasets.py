"""Human-labelled datasets used only as a yardstick (and for the supervised baseline)."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from p2e.frames import list_images

# Ultralytics Construction-PPE (CC BY 4.0) class ids -> spec class names.
CONSTRUCTION_PPE_MAP = {5: "person", 0: "helmet", 2: "vest", 10: "forklift"}


def _label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(img: Path, mapping: dict[int, str], class_names: list[str],
                     wh: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (boxes xyxy pixels, spec class indices) for one image."""
    if wh is None:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
    else:
        w, h = wh
    boxes, classes = [], []
    lp = _label_path(img)
    if lp.exists():
        for line in lp.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(parts[0])
            if c not in mapping:
                continue
            x, y, bw, bh = map(float, parts[1:5])
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
            classes.append(class_names.index(mapping[c]))
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, np.int64))


def remap_dataset(src_images: str | Path, mapping: dict[int, str], class_names: list[str],
                  out_dir: str | Path, val_fraction: float = 0.1, seed: int = 0) -> Path:
    """Copy a YOLO dataset keeping only mapped classes, with the same train/val
    split rule as auto-labelling, so the supervised baseline and the auto-label
    edge model see exactly the same images."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    images = list_images(src_images)
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction)))
    for i, img in enumerate(images):
        s = "val" if i < n_val else "train"
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
        name = f"{img.parent.name}__{img.stem}"
        shutil.copyfile(img, out_dir / "images" / s / f"{name}{img.suffix.lower()}")
        lines = []
        lp = _label_path(img)
        if lp.exists():
            for line in lp.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(parts[0]) in mapping:
                    lines.append(" ".join([str(class_names.index(mapping[int(parts[0])]))] + parts[1:5]))
        (out_dir / "labels" / s / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {"path": str(out_dir.resolve()), "train": "images/train", "val": "images/val",
            "names": {i: n for i, n in enumerate(class_names)}}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return out_dir / "data.yaml"
