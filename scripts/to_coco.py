"""Write a COCO-format copy of a YOLO dataset (one JSON per split, images alongside).

Used to prove the COCO importer end to end on a public dataset:
    python scripts/to_coco.py data/african-wildlife work/african-wildlife-coco
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.dataset import check, read_yolo  # noqa: E402


def main(src: str, out: str) -> None:
    items, names, _ = read_yolo(Path(src))
    kept, _ = check(items, names, "yolo")
    out_p = Path(out)
    (out_p / "annotations").mkdir(parents=True, exist_ok=True)
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    cid = {n: i + 1 for i, n in enumerate(names)}
    for split in ("train", "val", "test"):
        imgs, anns = [], []
        for it in (x for x in kept if x.split == split):
            (out_p / "images" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(it.image, out_p / "images" / split / it.image.name)
            iid = len(imgs) + 1
            imgs.append({"id": iid, "file_name": f"images/{split}/{it.image.name}", "width": it.w, "height": it.h})
            for b in it.boxes:
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cid[b.cls], "iscrowd": 0,
                             "bbox": [round(b.x1, 2), round(b.y1, 2), round(b.x2 - b.x1, 2), round(b.y2 - b.y1, 2)],
                             "area": round((b.x2 - b.x1) * (b.y2 - b.y1), 2)})
        (out_p / "annotations" / f"instances_{split}.json").write_text(
            json.dumps({"images": imgs, "annotations": anns, "categories": cats}))
        print(split, len(imgs), "images", len(anns), "boxes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
