"""Bring-your-own-dataset: import YOLO, COCO or Pascal VOC, check the labels, split, write a YOLO dataset.

    p2e dataset check  path/to/client_data            # report only
    p2e dataset import path/to/client_data --out work/datasets/site_a

The importer never trusts a client's labels. It reads every image header, clips or drops broken boxes, finds
exact and near duplicate images, keeps duplicates inside one split so the test score is not inflated, and writes
a report (report.json and report.md) next to the dataset.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


@dataclass
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Item:
    image: Path
    boxes: list[Box] = field(default_factory=list)
    split: str | None = None   # split given by the source, if any
    w: int = 0
    h: int = 0


# ---------------------------------------------------------------- format detection and readers

def detect_format(root: Path) -> str:
    root = Path(root)
    if root.is_file() and root.suffix == ".json":
        return "coco"
    if list(root.glob("*.yaml")) or (root / "labels").is_dir():
        return "yolo"
    if (root / "Annotations").is_dir() or list(root.rglob("*.xml"))[:1]:
        return "voc"
    if [p for p in root.rglob("*.json") if _looks_coco(p)][:1]:
        return "coco"
    raise ValueError(f"{root}: no YOLO (data.yaml or labels/), COCO (.json) or Pascal VOC (.xml) labels found")


def _looks_coco(p: Path) -> bool:
    try:
        with p.open(encoding="utf-8") as f:
            head = f.read(4096)
        return '"images"' in head or '"annotations"' in head or '"categories"' in head
    except OSError:
        return False


def _split_of(path: Path) -> str | None:
    import re
    parts = [s.lower() for s in path.parts]
    parts += [t for t in re.split(r"[^a-z]+", path.stem.lower()) if t]  # instances_train2017.json -> train
    for s, names in (("train", ("train", "training")), ("val", ("val", "valid", "validation")), ("test", ("test",))):
        if any(n in parts for n in names):
            return s
    return None


def read_yolo(root: Path) -> tuple[list[Item], list[str], list[str]]:
    problems: list[str] = []
    names: list[str] = []
    ymls = sorted(root.glob("*.yaml"))
    if ymls:
        raw = yaml.safe_load(ymls[0].read_text(encoding="utf-8")) or {}
        n = raw.get("names")
        names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n or [])
    items: list[Item] = []
    max_cls = -1
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and "images" in p.parts):
        rel = list(img.parts)
        rel[len(rel) - 1 - rel[::-1].index("images")] = "labels"
        lab = Path(*rel).with_suffix(".txt")
        it = Item(img, split=_split_of(img.relative_to(root)))
        if lab.exists():
            for ln, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
                f = line.split()
                if not f:
                    continue
                if len(f) < 5:
                    problems.append(f"{lab.name}:{ln}: expected 'class x y w h', got {line.strip()!r}")
                    continue
                try:
                    c = int(float(f[0]))
                    x, y, bw, bh = map(float, f[1:5])
                except ValueError:
                    problems.append(f"{lab.name}:{ln}: not numbers: {line.strip()!r}")
                    continue
                if len(f) > 5:  # a segmentation polygon: use its bounding box
                    pts = np.array(list(map(float, f[1:])), np.float32).reshape(-1, 2)
                    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
                    x, y, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                max_cls = max(max_cls, c)
                it.boxes.append(Box(str(c), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))  # normalised for now
        items.append(it)
    if not names:
        names = [str(i) for i in range(max_cls + 1)]
        problems.append("no data.yaml with class names: classes are numbered 0..N-1")
    for it in items:
        for b in it.boxes:
            k = int(b.cls)
            if k >= len(names) or k < 0:
                problems.append(f"{it.image.name}: class id {k} is not in the {len(names)} names of data.yaml")
                b.cls = f"unknown_{k}"
            else:
                b.cls = names[k]
            b.x1 = b.x1  # still normalised; scaled once the image size is known
    return items, names, problems


def read_coco(root: Path) -> tuple[list[Item], list[str], list[str]]:
    jsons = [root] if root.is_file() else [p for p in sorted(root.rglob("*.json")) if _looks_coco(p)]
    problems: list[str] = []
    items: list[Item] = []
    names: list[str] = []
    for jp in jsons:
        d = json.loads(jp.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        for n in cats.values():
            if n not in names:
                names.append(n)
        by_img: dict = defaultdict(list)
        for a in d.get("annotations", []):
            by_img[a["image_id"]].append(a)
        split = _split_of(jp.relative_to(jp.parent.parent) if not root.is_file() else Path(jp.name)) \
            or _split_of(Path(jp.stem))
        for im in d.get("images", []):
            path = _find_image(jp.parent, im["file_name"])
            it = Item(path, split=split)
            for a in by_img.get(im["id"], []):
                if a.get("iscrowd"):
                    continue
                if a["category_id"] not in cats:
                    problems.append(f"{im['file_name']}: category id {a['category_id']} not in categories")
                    continue
                x, y, w, h = a["bbox"]
                it.boxes.append(Box(cats[a["category_id"]], x, y, x + w, y + h))
            items.append(it)
    return items, names, problems


def _find_image(base: Path, name: str) -> Path:
    for cand in (base / name, base / "images" / name, base.parent / "images" / name, base.parent / name):
        if cand.exists():
            return cand
    hits = list(base.parent.rglob(Path(name).name))
    return hits[0] if hits else base / name


def read_voc(root: Path) -> tuple[list[Item], list[str], list[str]]:
    problems: list[str] = []
    items: list[Item] = []
    names: list[str] = []
    split_lists: dict[str, str] = {}
    for s in SPLITS + ("trainval",):
        for f in root.rglob(f"ImageSets/Main/{s}.txt"):
            for stem in f.read_text().split():
                split_lists.setdefault(stem, "train" if s == "trainval" else s)
    for xp in sorted(root.rglob("*.xml")):
        try:
            r = ET.parse(xp).getroot()
        except ET.ParseError as e:
            problems.append(f"{xp.name}: bad XML ({e})")
            continue
        fname = (r.findtext("filename") or xp.with_suffix(".jpg").name).strip()
        img = None
        for cand in (xp.parent.parent / "JPEGImages" / fname, xp.parent / fname, xp.with_name(fname)):
            if cand.exists():
                img = cand
                break
        if img is None:
            hits = list(root.rglob(fname))
            img = hits[0] if hits else xp.parent / fname
        it = Item(img, split=split_lists.get(xp.stem) or _split_of(xp.relative_to(root)))
        for o in r.findall("object"):
            n = (o.findtext("name") or "").strip()
            bb = o.find("bndbox")
            if not n or bb is None:
                problems.append(f"{xp.name}: object without name or bndbox")
                continue
            if n not in names:
                names.append(n)
            try:
                it.boxes.append(Box(n, *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
            except (TypeError, ValueError):
                problems.append(f"{xp.name}: bndbox with missing numbers")
        items.append(it)
    return items, names, problems


READERS = {"yolo": read_yolo, "coco": read_coco, "voc": read_voc}


# ---------------------------------------------------------------- checks

def _hashes(img: np.ndarray) -> tuple[int, int]:
    """Average hash (8x8) and difference hash (16x16): two images count as near copies only when both agree."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    a = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA)
    d = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    to_int = lambda bits: int("".join("1" if x else "0" for x in bits.flatten()), 2)  # noqa: E731
    return to_int(a > a.mean()), to_int(d[:, 1:] > d[:, :-1])


def check(items: list[Item], names: list[str], fmt: str, min_box_px: float = 4.0,
          rare_below: int = 30) -> tuple[list[Item], dict]:
    """Read every image, scale and clip boxes, drop broken ones, and find duplicates. Returns kept items + report."""
    stats = Counter()
    issues: dict[str, list[str]] = defaultdict(list)
    kept: list[Item] = []
    md5_seen: dict[str, Path] = {}
    ahashes: list[tuple[tuple[int, int], int]] = []  # (hashes, index in kept)
    groups: dict[int, int] = {}  # kept index -> duplicate group id
    for it in items:
        if not it.image.exists():
            issues["missing_image"].append(str(it.image))
            continue
        data = it.image.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            issues["unreadable_image"].append(it.image.name)
            continue
        it.h, it.w = img.shape[:2]
        digest = hashlib.md5(data).hexdigest()
        if digest in md5_seen:
            issues["exact_duplicate"].append(f"{it.image.name} = {md5_seen[digest].name}")
            stats["exact_duplicates_dropped"] += 1
            continue
        md5_seen[digest] = it.image
        boxes = []
        for b in it.boxes:
            if fmt == "yolo":
                b.x1, b.x2, b.y1, b.y2 = b.x1 * it.w, b.x2 * it.w, b.y1 * it.h, b.y2 * it.h
            outside = b.x1 < -1 or b.y1 < -1 or b.x2 > it.w + 1 or b.y2 > it.h + 1
            x1, y1 = max(0.0, min(b.x1, b.x2)), max(0.0, min(b.y1, b.y2))
            x2, y2 = min(float(it.w), max(b.x1, b.x2)), min(float(it.h), max(b.y1, b.y2))
            if outside:
                stats["boxes_clipped"] += 1
                issues["box_outside_image"].append(it.image.name)
            if x2 - x1 < 1 or y2 - y1 < 1:
                stats["boxes_dropped_empty"] += 1
                issues["empty_box"].append(it.image.name)
                continue
            if min(x2 - x1, y2 - y1) < min_box_px:
                stats["boxes_tiny"] += 1
                issues["tiny_box"].append(it.image.name)
            boxes.append(Box(b.cls, x1, y1, x2, y2))
        it.boxes = boxes
        if not boxes:
            stats["images_without_boxes"] += 1
        h = _hashes(img)
        idx = len(kept)
        kept.append(it)
        for oh, oi in ahashes:
            if bin(h[0] ^ oh[0]).count("1") <= 3 and bin(h[1] ^ oh[1]).count("1") <= 24:  # near copy: same group
                groups[idx] = groups.get(oi, oi)
                issues["near_duplicate"].append(f"{it.image.name} ~ {kept[oi].image.name}")
                break
        ahashes.append((h, idx))
    counts = Counter(b.cls for it in kept for b in it.boxes)
    used = [n for n in names if counts.get(n)] + sorted(set(counts) - set(names))
    for n in names:
        if not counts.get(n):
            issues["class_without_boxes"].append(n)
        elif counts[n] < rare_below:
            issues["rare_class"].append(f"{n}: {counts[n]} boxes")
    for i, it in enumerate(kept):
        it._group = groups.get(i, i)  # type: ignore[attr-defined]
    report = {"format": fmt, "images_found": len(items), "images_kept": len(kept), "classes": used,
              "boxes_per_class": dict(counts), "stats": dict(stats),
              "issues": {k: {"count": len(v), "examples": v[:10]} for k, v in issues.items()}}
    return kept, report


def assign_splits(items: list[Item], seed: int = 0, frac=(0.7, 0.15, 0.15)) -> dict:
    """Keep the source's split when every image has one; otherwise split by duplicate group, so near duplicates
    never land on both sides of the train/test line."""
    if items and all(it.split for it in items):
        source = "kept from the dataset"
        have = {it.split for it in items}
        if "test" not in have:
            # Only train/val given: the given val becomes the untouched test split (the score to report),
            # and a new validation split for choosing the best epoch is carved out of train.
            for it in items:
                if it.split == "val":
                    it.split = "test"
            source = "kept from the dataset; its val split is used as test and a new val is carved from train"
            if "val" not in have:  # train only
                tr = [it for it in items if it.split == "train"]
                random.Random(seed + 1).shuffle(tr)
                for it in tr[: max(1, int(len(tr) * 0.15))]:
                    it.split = "test"
                source = "train only in the dataset: 15% carved out as test, 15% as val"
        tr = [it for it in items if it.split == "train"]
        if not any(it.split == "val" for it in items):
            random.Random(seed).shuffle(tr)
            for it in tr[: max(1, int(len(tr) * 0.15))]:
                it.split = "val"
    else:
        by_group: dict[int, list[Item]] = defaultdict(list)
        for it in items:
            by_group[getattr(it, "_group", id(it))].append(it)
        keys = sorted(by_group)
        random.Random(seed).shuffle(keys)
        n = len(items)
        acc = 0
        for k in keys:
            s = "train" if acc < frac[0] * n else "val" if acc < (frac[0] + frac[1]) * n else "test"
            for it in by_group[k]:
                it.split = s
            acc += len(by_group[k])
        source = f"made here, seed {seed}, {frac[0]:.0%}/{frac[1]:.0%}/{frac[2]:.0%} by duplicate group"
    # A test image that is a near copy of a training image inflates the test score: move it to train.
    by_group2: dict[int, set] = defaultdict(set)
    for it in items:
        by_group2[getattr(it, "_group", id(it))].add(it.split)
    moved = []
    for it in items:
        sp = by_group2[getattr(it, "_group", id(it))]
        if it.split == "test" and sp - {"test"}:
            it.split = "train"
            moved.append(it.image.name)
    return {"split_source": source, "images_per_split": dict(Counter(it.split for it in items)),
            "test_images_moved_to_train_as_near_copies": len(moved), "moved_examples": moved[:10]}


# ---------------------------------------------------------------- writer

def write_yolo(items: list[Item], classes: list[str], out: Path) -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    index = {n: i for i, n in enumerate(classes)}
    used_names: set[str] = set()
    for it in items:
        name = it.image.name
        if name in used_names:  # same file name in two folders
            name = f"{hashlib.md5(str(it.image).encode()).hexdigest()[:8]}_{name}"
        used_names.add(name)
        (out / "images" / it.split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / it.split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(it.image, out / "images" / it.split / name)
        lines = [f"{index[b.cls]} {(b.x1 + b.x2) / 2 / it.w:.6f} {(b.y1 + b.y2) / 2 / it.h:.6f} "
                 f"{(b.x2 - b.x1) / it.w:.6f} {(b.y2 - b.y1) / it.h:.6f}" for b in it.boxes]
        (out / "labels" / it.split / Path(name).with_suffix(".txt").name).write_text("\n".join(lines))
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {i: n for i, n in enumerate(classes)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return out / "data.yaml"


def report_markdown(r: dict) -> str:
    lines = [f"# Dataset report", "", f"- Format read: {r['format']}",
             f"- Images: {r['images_kept']} kept of {r['images_found']} found",
             f"- Split: {r['split']['split_source']}: " + ", ".join(f"{k} {v}" for k, v in sorted(r['split']['images_per_split'].items())),
             f"- Test images moved to train because they nearly copy a training image: "
             f"{r['split']['test_images_moved_to_train_as_near_copies']}", "",
             "| Class | Boxes |", "|---|---|"]
    lines += [f"| {c} | {r['boxes_per_class'].get(c, 0)} |" for c in r["classes"]]
    lines += ["", "## Problems found", ""]
    if not r["issues"]:
        lines.append("None.")
    for k, v in sorted(r["issues"].items()):
        ex = "; ".join(v["examples"][:3])
        lines.append(f"- **{k.replace('_', ' ')}:** {v['count']}" + (f" (for example {ex})" if ex else ""))
    if r["stats"]:
        lines += ["", "Fixes applied: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(r["stats"].items()))]
    return "\n".join(lines) + "\n"


def import_dataset(src: str | Path, out: str | Path | None = None, fmt: str | None = None, seed: int = 0) -> dict:
    src = Path(src)
    fmt = fmt or detect_format(src)
    items, names, problems = READERS[fmt](src)
    kept, report = check(items, names, fmt)
    if not kept:
        raise ValueError(f"{src}: no usable images")
    if problems:
        report["issues"]["label_file_problem"] = {"count": len(problems), "examples": problems[:10]}
    report["split"] = assign_splits(kept, seed=seed)
    if out is not None:
        report["data_yaml"] = str(write_yolo(kept, report["classes"], Path(out)))
        (Path(out) / "report.json").write_text(json.dumps(report, indent=2))
        (Path(out) / "report.md").write_text(report_markdown(report))
    return report
