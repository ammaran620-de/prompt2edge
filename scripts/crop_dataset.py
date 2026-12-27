"""Build hard hat and vest crop sets for the two-stage check, from labelled people only.

Each labelled person gives up to two crops: the head region (hard hat yes or no) and the torso region (vest yes or
no), the same regions the alert rules use (p2e/runtime/rules.py). A crop is labelled "yes" when a human hard hat or
vest box covers the region, "no" when a human no_helmet or no_vest box covers it, and is left out otherwise, as the
dataset card asks for unlabelled people. Sources:

  * Construction-PPE training images (CC BY 4.0) with their original no_helmet and no_vest labels. The split follows
    our 4-class copy (work/human_ppe_v2): its 80 validation images stay validation, and the 2 images removed by the
    label fixes stay out. The 200 test images are never read.
  * University of Maryland forklift yard frames (CC BY 4.0, work/maryland_gear05): every signaller wears a hard hat
    and vest, so only "yes" crops; split by video as before.

    python scripts/crop_dataset.py --construction <construction-ppe> --ours work/human_ppe_v2 \
        --maryland work/maryland_gear05 --out work/crops --report results/twostage/crops.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.runtime.rules import overlap_fraction, region_box  # noqa: E402

# Construction-PPE original class ids, and our 4-class ids
C_HELMET, C_VEST, C_PERSON, C_NO_HELMET, C_NO_VEST = 0, 2, 5, 6, 11
O_PERSON, O_HELMET, O_VEST = 0, 1, 2
TASKS = {"helmet": "top", "vest": "torso"}
SIZE = 128


def read_boxes(lp: Path, w: int, h: int) -> dict[int, list[np.ndarray]]:
    by: dict[int, list[np.ndarray]] = {}
    for line in lp.read_text().splitlines() if lp.exists() else []:
        c, x, y, bw, bh = map(float, line.split()[:5])
        by.setdefault(int(c), []).append(np.array([(x - bw / 2) * w, (y - bh / 2) * h,
                                                   (x + bw / 2) * w, (y + bh / 2) * h], np.float32))
    return by


def status(person, boxes, region, yes_cls, no_cls) -> bool | None:
    reg = region_box(person, region)
    if no_cls is not None and any(overlap_fraction(b, reg) >= 0.5 for b in boxes.get(no_cls, [])):
        return False
    if any(overlap_fraction(b, reg) >= 0.3 for b in boxes.get(yes_cls, [])):
        return True
    return None


def crop(img: np.ndarray, person: np.ndarray, region: str, pad: float = 0.15) -> np.ndarray | None:
    """Square crop around the body region, padded, clipped to the frame, resized to SIZE."""
    x1, y1, x2, y2 = region_box(person, region)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    h, w = img.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if c - a < 4 or d - b < 4:
        return None
    return cv2.resize(img[b:d, a:c], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def emit(out: Path, task: str, split: str, label: bool, name: str, im: np.ndarray, counts: dict) -> None:
    d = out / task / split / ("yes" if label else "no")
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / name), im)
    key = f"{task}/{split}/{'yes' if label else 'no'}"
    counts[key] = counts.get(key, 0) + 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--construction", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--maryland", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    out, counts, skipped = Path(a.out), {}, {"unknown": 0, "too_small": 0}
    cons = Path(a.construction)
    for split in ("train", "val"):
        for ip in sorted((Path(a.ours) / "images" / split).glob("*.jpg")):
            orig = ip.name.split("__", 1)[1] if "__" in ip.name else ip.name
            src = cons / "images" / "train" / orig
            if not src.exists():
                continue  # not a Construction-PPE image (no explicit no_helmet / no_vest labels)
            img = cv2.imread(str(src))
            h, w = img.shape[:2]
            bx = read_boxes(cons / "labels" / "train" / Path(orig).with_suffix(".txt"), w, h)
            for k, person in enumerate(bx.get(C_PERSON, [])):
                for task, region in TASKS.items():
                    yes_c, no_c = (C_HELMET, C_NO_HELMET) if task == "helmet" else (C_VEST, C_NO_VEST)
                    s = status(person, bx, region, yes_c, no_c)
                    if s is None:
                        skipped["unknown"] += 1
                        continue
                    im = crop(img, person, region)
                    if im is None:
                        skipped["too_small"] += 1
                        continue
                    emit(out, task, split, s, f"cppe_{Path(orig).stem}_{k}.jpg", im, counts)
        for ip in sorted((Path(a.maryland) / "images" / split).glob("*.jpg")):
            img = cv2.imread(str(ip))
            h, w = img.shape[:2]
            bx = read_boxes(Path(str(ip).replace("/images/", "/labels/")).with_suffix(".txt"), w, h)
            for k, person in enumerate(bx.get(O_PERSON, [])):
                for task, region in TASKS.items():
                    s = status(person, bx, region, O_HELMET if task == "helmet" else O_VEST, None)
                    if s is None:
                        skipped["unknown"] += 1
                        continue
                    im = crop(img, person, region)
                    if im is None:
                        skipped["too_small"] += 1
                        continue
                    emit(out, task, split, s, f"umd_{ip.stem}_{k}.jpg", im, counts)
    rep = {"what": __doc__.strip().splitlines()[0], "crop_size": SIZE, "counts": dict(sorted(counts.items())),
           "left_out": skipped}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
