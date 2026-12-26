"""Apply the label fixes in results/labels/fixes.json to a copy of the training data.

    python scripts/label_fixes.py --src work/human_ppe --dst work/human_ppe_v2

The source folder is left as it is. Boxes are given in pixels and written as YOLO lines.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["person", "helmet", "vest", "forklift"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--fixes", default=str(ROOT / "results" / "labels" / "fixes.json"))
    a = ap.parse_args(argv)
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    fx = json.loads(Path(a.fixes).read_text())
    where = {p.name: p for p in (dst / "images").rglob("*.jpg")}
    done = Counter()
    for r in fx["remove_images"]:
        p = where.pop(r["image"])
        (dst / "labels" / p.parent.name / f"{p.stem}.txt").unlink(missing_ok=True)
        p.unlink()
        done["removed images"] += 1
    for r in fx["add"]:
        p = where[r["image"]]
        h, w = cv2.imread(str(p)).shape[:2]
        x1, y1, x2, y2 = r["box"]
        line = f"{NAMES.index(r['class'])} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
        lp = dst / "labels" / p.parent.name / f"{p.stem}.txt"
        text = lp.read_text() if lp.exists() else ""
        lp.write_text(text + ("" if not text or text.endswith("\n") else "\n") + line)
        done[f"added {r['class']}"] += 1
    (dst / "data.yaml").write_text((src / "data.yaml").read_text().replace(str(src), str(dst)))
    print(json.dumps(dict(done)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
