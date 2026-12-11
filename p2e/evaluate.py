"""Score any predictor on a human-labelled test set with one shared metric."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from p2e.datasets import read_yolo_labels
from p2e.metrics import detection_metrics
from p2e.teachers import Detections

Predictor = Callable[[list[np.ndarray]], list[Detections]]


def yolo_predictor(weights: str | Path, imgsz: int = 640, conf: float = 0.001, iou: float = 0.6,
                   device: str = "cpu") -> Predictor:
    """Wrap an Ultralytics model (.pt, ONNX or OpenVINO folder) as a predictor."""
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")

    def predict(images: list[np.ndarray]) -> list[Detections]:
        out = []
        for im in images:  # batch 1: matches how a camera frame is served
            r = model.predict(im, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
            b = r.boxes
            out.append(Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                                  b.cls.cpu().numpy().astype(np.int64)))
        return out

    return predict


def evaluate(predictor: Predictor, images: list[Path], mapping: dict[int, str], class_names: list[str],
             label: str, batch: int = 1, warmup: int = 3) -> dict:
    frames = [cv2.imread(str(p)) for p in images]
    gts = [read_yolo_labels(p, mapping, class_names, (f.shape[1], f.shape[0])) for p, f in zip(images, frames)]
    if warmup:
        predictor(frames[:warmup])
    preds, seconds = [], 0.0
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        t = time.perf_counter()
        dets = predictor(chunk)
        seconds += time.perf_counter() - t
        preds.extend((d.boxes, d.scores, d.classes) for d in dets)
    m = detection_metrics(gts, preds, class_names)
    m.update({"model": label, "images": len(images), "ms_per_image": round(1000 * seconds / max(len(images), 1), 1)})
    return m


def save(results: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2))
