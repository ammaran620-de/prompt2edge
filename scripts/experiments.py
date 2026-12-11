"""Reproduce every number on the project page.

Steps (run in order, or `all`):
  data        download Ultralytics Construction-PPE (CC BY 4.0) and Intel sample videos (CC BY 4.0)
  autolabel   label the 800 training images from text prompts only (no human labels)
  gtdata      build the human-labelled training set for the supervised baseline (same split)
  train       train two distilled edge models (spec.student): one on teacher labels, one on human labels
  eval        score the teacher and both edge models on the 200 held-out human-labelled images
  export      export the teacher-label edge model to ONNX, OpenVINO FP32 and OpenVINO INT8; score each
  rules       person-level PPE violation precision/recall, with and without the crop verifier
  capacity    cameras per CPU at 5 analysed fps, with and without the motion gate
  report      write results/summary.json and regenerate docs/index.html

All outputs land in results/. Hardware is recorded with every result.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = Path(os.environ.get("P2E_DATA", ROOT / "data"))
WORK = Path(os.environ.get("P2E_WORK", ROOT / "work"))
RESULTS = ROOT / "results"
SPEC = ROOT / "configs" / "construction_ppe.yaml"
PPE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
VIDEOS_REPO = "https://github.com/intel-iot-devkit/sample-videos.git"
VIDEOS = ["worker-zone-detection.mp4", "people-detection.mp4", "store-aisle-detection.mp4",
          "person-bicycle-car-detection.mp4", "one-by-one-person-detection.mp4"]


def hardware() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    try:
        import openvino
        info["openvino"] = openvino.__version__
    except ImportError:
        pass
    return info


def write(name: str, payload) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote results/{name}.json")


def ppe_dir() -> Path:
    return DATA / "construction-ppe"


def test_images() -> list[Path]:
    from p2e.frames import list_images
    return list_images(ppe_dir() / "images" / "val")


def step_data(_):
    import requests
    DATA.mkdir(parents=True, exist_ok=True)
    if not (ppe_dir() / "images" / "val").exists():
        z = DATA / "construction-ppe.zip"
        with requests.get(PPE_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with z.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        zipfile.ZipFile(z).extractall(DATA)
    vids = DATA / "sample-videos"
    if not vids.exists():
        subprocess.run(["git", "clone", "--depth", "1", VIDEOS_REPO, str(vids)], check=True)
    # CCTV analytics normally runs on the camera's sub-stream; make 640x360 / 15 fps versions.
    sub = DATA / "substreams"
    sub.mkdir(exist_ok=True)
    for v in VIDEOS:
        out = sub / v
        if not out.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vids / v), "-vf",
                            "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,fps=15",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", str(out)], check=True)
    print("data ready")


def step_autolabel(_):
    from p2e.autolabel import autolabel
    from p2e.config import load_spec
    from p2e.frames import list_images
    from p2e.teachers import build_teacher
    spec = load_spec(SPEC)
    teacher = build_teacher(spec)
    stats = autolabel(list_images(ppe_dir() / "images" / "train"), spec, teacher, WORK / "autolabel_ppe")
    write("autolabel", stats)


def step_gtdata(_):
    from p2e.config import load_spec
    from p2e.datasets import CONSTRUCTION_PPE_MAP, remap_dataset
    spec = load_spec(SPEC)
    remap_dataset(ppe_dir() / "images" / "train", CONSTRUCTION_PPE_MAP, spec.class_names, WORK / "human_ppe")


def step_train(args):
    from p2e.config import load_spec
    from p2e.train import train_student
    runs = {}
    for name, data in [("edge_auto", WORK / "autolabel_ppe" / "data.yaml"),
                       ("edge_human", WORK / "human_ppe" / "data.yaml")]:
        if args.only and name != args.only:
            continue
        runs[name] = train_student(data, WORK / "train", name, weights=load_spec(SPEC).student, epochs=args.epochs,
                                   imgsz=640, batch=16, seed=0, workers=4)
    prev = json.loads((RESULTS / "train.json").read_text()) if (RESULTS / "train.json").exists() else {}
    prev.update(runs)
    write("train", {**prev, "hardware": hardware()})


def step_eval(_):
    from p2e.config import load_spec
    from p2e.datasets import CONSTRUCTION_PPE_MAP
    from p2e.evaluate import evaluate, yolo_predictor
    from p2e.teachers import build_teacher
    spec = load_spec(SPEC)
    imgs = test_images()
    res = []
    # Teacher scored with a low floor so its precision-recall curve is complete, like the edge models'.
    low = dataclasses.replace(spec, classes=[dataclasses.replace(c, teacher_conf=0.01) for c in spec.classes])
    res.append(evaluate(build_teacher(low).predict, imgs, CONSTRUCTION_PPE_MAP, spec.class_names,
                        f"teacher ({spec.teacher_weights}, text prompts)"))
    for name in ("edge_auto", "edge_human"):
        w = WORK / "train" / name / "weights" / "best.pt"
        res.append(evaluate(yolo_predictor(w), imgs, CONSTRUCTION_PPE_MAP, spec.class_names,
                            f"{name} ({load_spec(SPEC).student}, PyTorch FP32)"))
    write("eval", {"test_set": "Construction-PPE val split, 200 images, human labels", "results": res,
                   "hardware": hardware()})


def step_export(args):
    from ultralytics import YOLO

    from p2e.config import load_spec
    from p2e.datasets import CONSTRUCTION_PPE_MAP
    from p2e.evaluate import evaluate, yolo_predictor
    spec = load_spec(SPEC)
    prev = json.loads((RESULTS / "export.json").read_text()).get("results", []) if (RESULTS / "export.json").exists() else []
    out = {r["model"]: r for r in prev}
    # INT8 calibration uses each model's own training images (teacher-labelled or human-labelled).
    runs = [("edge_auto", "autolabel_ppe"), ("edge_human", "human_ppe")]
    if args.only and args.only not in dict(runs):  # further runs trained on the human labels
        runs.append((args.only, "human_ppe"))
    for run, calib in runs:
        if args.only and run != args.only:
            continue
        best = WORK / "train" / run / "weights" / "best.pt"
        targets = [("onnx", {"format": "onnx", "simplify": True}),
                   ("openvino_fp32", {"format": "openvino"}),
                   ("openvino_int8", {"format": "openvino", "int8": True,
                                      "data": str(WORK / calib / "data.yaml"), "fraction": 1.0})]
        for label, kw in targets:
            t = time.perf_counter()
            path = YOLO(str(best)).export(imgsz=640, **kw)
            secs = time.perf_counter() - t
            size = sum(p.stat().st_size for p in Path(path).rglob("*")) if Path(path).is_dir() else Path(path).stat().st_size
            m = evaluate(yolo_predictor(path), test_images(), CONSTRUCTION_PPE_MAP, spec.class_names, f"{run} {label}")
            m.update({"export_seconds": round(secs, 1), "size_mb": round(size / 1e6, 2), "path": str(path)})
            out[m["model"]] = m
    write("export", {"note": "INT8 calibration uses each model's own training images only", "results": list(out.values()),
                     "hardware": hardware()})


def step_rules(_):
    from scripts.rule_eval import run_rule_eval
    write("rules", {**run_rule_eval(WORK, ppe_dir(), SPEC), "hardware": hardware()})


def step_capacity(args):
    from scripts.capacity import run_capacity
    write("capacity", {**run_capacity(WORK, DATA / "substreams", ROOT / "p2e" / "assets" / "ppe.yaml", seconds=args.seconds),
                       "hardware": hardware()})


def step_report(_):
    from p2e.report import build_report, update_readme
    build_report(RESULTS, ROOT / "docs" / "index.html")
    update_readme(RESULTS, ROOT / "README.md")


STEPS = {"data": step_data, "autolabel": step_autolabel, "gtdata": step_gtdata, "train": step_train,
         "eval": step_eval, "export": step_export, "rules": step_rules, "capacity": step_capacity,
         "report": step_report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--only", default=None, help="train only this run name")
    ap.add_argument("--seconds", type=float, default=60.0, help="capacity test length per setting")
    args = ap.parse_args()
    for name in (STEPS if args.step == "all" else [args.step]):
        print(f"== {name}")
        STEPS[name](args)


if __name__ == "__main__":
    main()
