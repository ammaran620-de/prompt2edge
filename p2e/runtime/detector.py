"""Detector wrapper for runtime: any Ultralytics-loadable model (.pt, ONNX, OpenVINO)."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from p2e.teachers import Detections


class Detector:
    def __init__(self, weights: str | Path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.6,
                 device: str = "cpu") -> None:
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights, task="detect")
        self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device
        self._lock = threading.Lock()  # one inference at a time per model instance

    def __call__(self, frames: list[np.ndarray], imgsz: int | None = None, conf: float | None = None) -> list[Detections]:
        if not frames:
            return []
        kw = dict(imgsz=imgsz or self.imgsz, conf=self.conf if conf is None else conf, iou=self.iou,
                  device=self.device, verbose=False)
        with self._lock:
            if self.weights.endswith(".pt"):
                results = self.model.predict(frames, **kw)
            else:
                # Exported models (ONNX / OpenVINO) are built with a static batch of 1 and a
                # fixed input size; feed frames one by one through the same compiled model.
                results = [self.model.predict(f, **{**kw, "imgsz": self.imgsz})[0] for f in frames]
        out = []
        for r in results:
            b = r.boxes
            out.append(Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                                  b.cls.cpu().numpy().astype(np.int64)))
        return out
