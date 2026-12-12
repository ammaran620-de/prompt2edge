"""One command from a client's dataset to a deployable, registered model.

    p2e build --dataset path/to/client_data --name site_a [--base yolo26n.pt --epochs 30 --imgsz 640]

Steps: import and check the labels (p2e.dataset) -> train (Ultralytics) -> score on the held-out test split ->
export OpenVINO INT8 for CPUs -> score the INT8 model on the same test split -> time it on this CPU ->
compare with a model already in the registry, when the classes match -> register as models/<name>/vN with a
card (card.json), a spec (classes, thresholds, rules) and a report (report.md).

The test split is never used for training, early stopping or threshold choice.
"""
from __future__ import annotations

import json
import platform
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from p2e.dataset import import_dataset
from p2e import registry


def _ultra_metrics(model_path: str, data_yaml: str, imgsz: int, task: str | None = "detect") -> dict:
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    m = YOLO(model_path, task=task)
    r = m.val(data=data_yaml, split="test", imgsz=imgsz, batch=1, device="cpu", plots=False, verbose=False)
    names = r.names
    per = {names[int(c)]: round(float(ap), 4) for c, ap in zip(r.box.ap_class_index, r.box.ap50)}
    return {"map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4), "ap50_per_class": per}


def _speed(model_dir: Path, images: list[Path], imgsz: int, n: int = 60) -> float:
    import cv2

    from p2e.runtime.detector import Detector

    det = Detector(model_dir, imgsz=imgsz, conf=0.25)
    frames = [cv2.imread(str(p)) for p in images[: n + 5]]
    det(frames[:3])  # warm-up
    times = []
    for f in frames[3:]:
        t0 = time.perf_counter()
        det([f])
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 1)


def _write_spec(path: Path, name: str, classes: list[str], imgsz: int, rules_file: str | None) -> None:
    spec = {"name": name, "student": "trained by p2e build", "imgsz": imgsz,
            "classes": [{"name": c, "prompts": [c], "conf": 0.35} for c in classes], "rules": []}
    if rules_file:
        extra = yaml.safe_load(Path(rules_file).read_text(encoding="utf-8")) or {}
        spec["rules"] = extra.get("rules", [])
        for c in spec["classes"]:
            if c["name"] in (extra.get("thresholds") or {}):
                c["conf"] = float(extra["thresholds"][c["name"]])
    path.write_text("# Written by p2e build. Edit thresholds and rules here; class order must stay as trained.\n"
                    + yaml.safe_dump(spec, sort_keys=False))


def _report(card: dict) -> str:
    t, i8 = card["test"], card["test_int8"]
    lines = [f"# {card['name']} {card['version']}", "",
             f"Trained {card['created_utc'][:10]} from `{card['dataset']['source']}` ({card['dataset']['format']}).", "",
             "| Held-out test split | PyTorch | OpenVINO INT8 (deployed) |", "|---|---|---|",
             f"| mAP@50 | {t['map50']:.1%} | {i8['map50']:.1%} |",
             f"| mAP@50-95 | {t['map50_95']:.1%} | {i8['map50_95']:.1%} |",
             f"| Precision / recall | {t['precision']:.1%} / {t['recall']:.1%} | {i8['precision']:.1%} / {i8['recall']:.1%} |", "",
             f"Speed on this CPU ({card['hardware']}): {card['speed_ms_per_image']} ms per image at {card['imgsz']} px.", "",
             "| Class | AP@50 (INT8) |", "|---|---|"]
    lines += [f"| {c} | {ap:.1%} |" for c, ap in i8["ap50_per_class"].items()]
    if card.get("compared_with"):
        c = card["compared_with"]
        lines += ["", f"Compared with {c['ref']} on the same test split: mAP@50 {c['map50']:.1%} -> {i8['map50']:.1%} "
                      f"({'better' if i8['map50'] > c['map50'] else 'not better'}). Switch only if the new one is better."]
    d = card["dataset"]
    lines += ["", f"Dataset: {d['images_kept']} images, split {d['split']}. Label problems found and fixed are in "
                  "`dataset_report.md`.", "",
              f"Training: {card['train']['init_weights']}, {card['train']['epochs']} epochs, "
              f"{card['train']['train_seconds'] / 60:.0f} min on {card['train']['device']}."]
    return "\n".join(lines) + "\n"


def build(dataset: str, name: str, work: str = "work/builds", base: str = "yolo26n.pt", epochs: int = 30,
          imgsz: int = 640, batch: int = 16, compare: str | None = None, rules: str | None = None,
          fmt: str | None = None, seed: int = 0, registry_root: str | None = None) -> dict:
    from ultralytics import YOLO

    from p2e.frames import list_images
    from p2e.train import train_student

    reg = Path(registry_root).resolve() if registry_root else registry.root()
    work_p = Path(work).resolve() / name
    t_start = time.time()
    print(f"[1/6] importing and checking {dataset}", flush=True)
    ds = import_dataset(dataset, work_p / "dataset", fmt=fmt, seed=seed)
    data_yaml = ds["data_yaml"]
    print(f"[2/6] training {base} for {epochs} epochs at {imgsz} px", flush=True)
    tr = train_student(data_yaml, work_p / "train", "run", weights=base, epochs=epochs, imgsz=imgsz, batch=batch,
                       seed=seed)
    best = tr["best"]
    print("[3/6] scoring on the held-out test split", flush=True)
    test = _ultra_metrics(best, data_yaml, imgsz)
    print("[4/6] exporting OpenVINO INT8 (calibrated on the validation split) and scoring it", flush=True)
    ov_dir = Path(YOLO(best).export(format="openvino", int8=True, data=data_yaml, imgsz=imgsz, device="cpu"))
    test_int8 = _ultra_metrics(str(ov_dir), data_yaml, imgsz)
    print("[5/6] timing on this CPU", flush=True)
    test_imgs = list_images(Path(data_yaml).parent / "images" / "test")
    speed = _speed(ov_dir, test_imgs, imgsz)
    compared = None
    if compare:
        hit = registry.find(compare, reg)
        if hit is not None:
            card_old = json.loads((hit / "card.json").read_text())
            if card_old.get("classes") == ds["classes"]:
                m_old = _ultra_metrics(str(hit / "model"), data_yaml, imgsz)
                compared = {"ref": f"{hit.parent.name}@{hit.name}", **m_old}
    print("[6/6] registering", flush=True)
    vdir = registry.next_version(name, reg)
    (vdir / "model").mkdir(parents=True)
    for f in ov_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, vdir / "model" / f.name)
    _write_spec(vdir / "spec.yaml", name, ds["classes"], imgsz, rules)
    (vdir / "samples").mkdir()
    for p in test_imgs[:32]:  # held-out test photos for the dashboard's model view
        shutil.copy2(p, vdir / "samples" / p.name)
    shutil.copy2(work_p / "dataset" / "report.md", vdir / "dataset_report.md")
    card = {"name": name, "version": vdir.name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "classes": ds["classes"], "imgsz": imgsz,
            "dataset": {"source": str(dataset), "format": ds["format"], "images_kept": ds["images_kept"],
                        "split": ds["split"]["images_per_split"], "boxes_per_class": ds["boxes_per_class"],
                        "issues": {k: v["count"] for k, v in ds["issues"].items()}},
            "model_mb": round(sum(f.stat().st_size for f in (vdir / "model").iterdir()) / 1e6, 1),
            "train": {k: tr[k] for k in ("init_weights", "epochs", "imgsz", "batch", "seed", "device", "train_seconds")},
            "test": test, "test_int8": test_int8, "speed_ms_per_image": speed,
            "hardware": f"{platform.processor() or platform.machine()}, {__import__('os').cpu_count()} cores",
            "compared_with": compared, "total_minutes": round((time.time() - t_start) / 60, 1),
            "note": "Scores are on the dataset's held-out test split. Accuracy on a live site needs a trial in shadow mode."}
    (vdir / "card.json").write_text(json.dumps(card, indent=2))
    (vdir / "report.md").write_text(_report(card))
    print((vdir / "report.md").read_text(), flush=True)
    return card
