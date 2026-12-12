"""Bring-your-own-dataset: the three formats, the label checks, the split and the registry."""
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from p2e import registry
from p2e.dataset import detect_format, import_dataset


def _img(path: Path, seed: int, w: int = 320, h: int = 240) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (rng.random((h, w, 3)) * 255).astype(np.uint8))


def test_yolo_import_checks_and_splits(tmp_path):
    root = tmp_path / "yolo"
    for i in range(30):
        _img(root / "images" / f"im{i}.jpg", i)
        (root / "labels").mkdir(parents=True, exist_ok=True)
        lines = ["0 0.5 0.5 0.2 0.3", "1 0.95 0.5 0.3 0.2"]  # second box sticks out on the right: clipped
        if i == 3:
            lines.append("7 0.5 0.5 0.1 0.1")  # class id with no name
        if i == 4:
            lines.append("0 0.5 0.5 0 0")      # empty box: dropped
        (root / "labels" / f"im{i}.txt").write_text("\n".join(lines))
    (root / "images" / "dup.jpg").write_bytes((root / "images" / "im0.jpg").read_bytes())  # exact copy
    (root / "labels" / "dup.txt").write_text("0 0.5 0.5 0.2 0.3")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": {0: "person", 1: "helmet"}}))
    assert detect_format(root) == "yolo"
    r = import_dataset(root, tmp_path / "out")
    assert r["images_kept"] == 30 and r["stats"]["exact_duplicates_dropped"] == 1
    assert r["stats"]["boxes_clipped"] == 29  # dup.jpg sorts first, so im0 is the copy dropped and r["stats"]["boxes_dropped_empty"] == 1
    assert r["boxes_per_class"]["person"] == 30  # 29 + the kept copy and "unknown_7" in r["classes"]
    assert sum(r["split"]["images_per_split"].values()) == 30 and set(r["split"]["images_per_split"]) == {"train", "val", "test"}
    data = yaml.safe_load(Path(r["data_yaml"]).read_text())
    assert data["names"][0] == "person"
    lab = next((tmp_path / "out" / "labels" / "train").glob("*.txt")).read_text().split("\n")
    assert all(0 <= float(v) <= 1 for line in lab for v in line.split()[1:])  # clipped into the image
    assert (tmp_path / "out" / "report.md").read_text().startswith("# Dataset report")


def test_coco_import_keeps_splits(tmp_path):
    root = tmp_path / "coco"
    for k, split in enumerate(("train", "val", "test")):
        imgs, anns = [], []
        for i in range(4):
            name = f"{split}_{i}.jpg"
            _img(root / "images" / name, 100 * k + i)  # fixed seeds: str hash() changes per run
            imgs.append({"id": i + 1, "file_name": name, "width": 320, "height": 240})
            anns.append({"id": i + 1, "image_id": i + 1, "category_id": 3, "bbox": [10, 20, 50, 60], "iscrowd": 0})
        (root / "annotations").mkdir(parents=True, exist_ok=True)
        (root / "annotations" / f"instances_{split}.json").write_text(
            json.dumps({"images": imgs, "annotations": anns, "categories": [{"id": 3, "name": "forklift"}]}))
    assert detect_format(root) == "coco"
    r = import_dataset(root, tmp_path / "out")
    assert r["classes"] == ["forklift"] and r["split"]["split_source"] == "kept from the dataset"
    assert r["split"]["images_per_split"] == {"train": 4, "val": 4, "test": 4}


def test_voc_import(tmp_path):
    root = tmp_path / "voc"
    (root / "Annotations").mkdir(parents=True)
    for i in range(6):
        _img(root / "JPEGImages" / f"{i}.jpg", 100 + i)
        (root / "Annotations" / f"{i}.xml").write_text(
            f"<annotation><filename>{i}.jpg</filename><object><name>vest</name><bndbox><xmin>10</xmin>"
            f"<ymin>10</ymin><xmax>60</xmax><ymax>90</ymax></bndbox></object></annotation>")
    (root / "Annotations" / "broken.xml").write_text("<annotation><object>")
    assert detect_format(root) == "voc"
    r = import_dataset(root, tmp_path / "out")
    assert r["classes"] == ["vest"] and r["images_kept"] == 6
    assert r["issues"]["label_file_problem"]["count"] == 1


def test_registry_versions(tmp_path):
    for v in ("v1", "v2"):
        d = tmp_path / "site_a" / v
        (d / "model").mkdir(parents=True)
        (d / "card.json").write_text(json.dumps({"classes": ["person"], "test": {"map50": 0.8}, "created_utc": "x",
                                                 "speed_ms_per_image": 10}))
    assert registry.find("site_a", tmp_path).name == "v2"
    assert registry.find("site_a@v1", tmp_path).name == "v1"
    assert registry.find("site_a@v9", tmp_path) is None and registry.find("../etc", tmp_path) is None
    assert registry.next_version("site_a", tmp_path).name == "v3"
    assert [m["ref"] for m in registry.list_models(tmp_path)] == ["site_a@v1", "site_a@v2"]


def test_train_val_only_gets_untouched_test(tmp_path):
    root = tmp_path / "tv"
    for split, n in (("train", 20), ("val", 5)):
        for i in range(n):
            _img(root / "images" / split / f"{split}{i}.jpg", 500 + i + (100 if split == "val" else 0))
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split / f"{split}{i}.txt").write_text("0 0.5 0.5 0.2 0.2")
    (root / "data.yaml").write_text("names: [person]\n")
    r = import_dataset(root, tmp_path / "out")
    assert r["split"]["images_per_split"] == {"train": 17, "val": 3, "test": 5}
    assert all(p.name.startswith("val") for p in (tmp_path / "out" / "images" / "test").iterdir())
