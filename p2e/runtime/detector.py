"""Detector used by the live engine.

Two backends behind one call signature:

* ``OpenVINODetector`` runs an exported OpenVINO model folder with only ``openvino``,
  ``numpy`` and ``opencv``. This is the deployment path: no PyTorch, no Ultralytics,
  a ~10 MB INT8 model and a small install.
* ``UltralyticsDetector`` loads anything Ultralytics can (``.pt``, ONNX, OpenVINO). It is
  used for training-side work and comparisons and needs the full training install.

``Detector(path)`` picks the backend: an OpenVINO folder (or ``.xml``) goes to OpenVINO,
everything else to Ultralytics.
"""
from __future__ import annotations

import json

import threading
from pathlib import Path

import cv2
import numpy as np
import yaml

from p2e.types import Detections


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio, pad to a square with grey (114), as the model was trained."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top)


def decode(pred: np.ndarray, conf: float, iou: float, max_det: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLO detect head output (4 + nc, N) -> class-wise NMS'd boxes (xyxy in model pixels)."""
    p = pred.T  # (N, 4 + nc)
    cls_scores = p[:, 4:]
    classes = cls_scores.argmax(1)
    scores = cls_scores[np.arange(len(p)), classes]
    keep = scores >= conf
    if not keep.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    p, scores, classes = p[keep], scores[keep], classes[keep]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    xywh = np.stack([boxes[:, 0], boxes[:, 1], w, h], 1)
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), classes.tolist(), conf, iou)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    idx = idx[np.argsort(-scores[idx])][:max_det]
    return boxes[idx].astype(np.float32), scores[idx].astype(np.float32), classes[idx].astype(np.int64)


class OpenVINODetector:
    """Exported OpenVINO model (FP32 or INT8), static batch of 1, run frame by frame."""

    def __init__(self, path: str | Path, imgsz: int | None = None, conf: float = 0.25, iou: float = 0.6,
                 threads: int | None = None) -> None:
        import openvino as ov

        path = Path(path)
        xml = path if path.suffix == ".xml" else next(path.glob("*.xml"))
        meta_file = xml.parent / "metadata.yaml"
        meta = yaml.safe_load(meta_file.read_text()) if meta_file.exists() else {}
        self.names = {int(k): v for k, v in (meta.get("names") or {}).items()}
        self.label = meta.get("p2e_label") or _card_label(xml.parent) or xml.parent.name
        size = meta.get("imgsz") or [640, 640]
        self.model_size = int(size[0] if isinstance(size, (list, tuple)) else size)
        self.imgsz = imgsz or self.model_size
        self.conf, self.iou = conf, iou
        self.weights = str(path)
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = int(threads)
        self.compiled = core.compile_model(core.read_model(xml), "CPU", cfg)
        self._req = self.compiled.create_infer_request()
        self._lock = threading.Lock()

    def _one(self, frame: np.ndarray, conf: float) -> Detections:
        img, r, (px, py) = letterbox(frame, self.model_size)
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        with self._lock:
            pred = self._req.infer({0: x})[self.compiled.output(0)][0]
        boxes, scores, classes = decode(pred, conf, self.iou)
        if len(boxes):
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, frame.shape[1])
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, frame.shape[0])
        return Detections(boxes, scores, classes)

    def __call__(self, frames: list[np.ndarray], imgsz: int | None = None, conf: float | None = None) -> list[Detections]:
        # The compiled model has a fixed input size; crops (verifier) are letterboxed into it.
        c = self.conf if conf is None else conf
        return [self._one(f, c) for f in frames]


class UltralyticsDetector:
    """Any Ultralytics-loadable model. Needs the training install (torch + ultralytics)."""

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
                # Exported models are built with a static batch of 1 and a fixed input size.
                results = [self.model.predict(f, **{**kw, "imgsz": self.imgsz})[0] for f in frames]
        out = []
        for r in results:
            b = r.boxes
            out.append(Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                                  b.cls.cpu().numpy().astype(np.int64)))
        return out


def is_openvino(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix == ".xml" or (p.is_dir() and any(p.glob("*.xml")))


def Detector(weights: str | Path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.6, device: str = "cpu"):
    """Pick the lightest backend that can run these weights."""
    if is_openvino(weights):
        return OpenVINODetector(weights, imgsz=imgsz, conf=conf, iou=iou)
    return UltralyticsDetector(weights, imgsz=imgsz, conf=conf, iou=iou, device=device)


def filter_by_class(det: Detections, thresholds: list[float]) -> Detections:
    """Keep each detection only if it clears its own class threshold.

    A missing-item rule needs *less* confidence to accept that a vest is there than to raise
    an alarm about a person, so items usually get lower thresholds than subjects."""
    if not len(det):
        return det
    thr = np.asarray(thresholds, np.float32)[det.classes.clip(0, len(thresholds) - 1)]
    keep = det.scores >= thr
    return Detections(det.boxes[keep], det.scores[keep], det.classes[keep])


def _card_label(model_dir: Path) -> str | None:
    """`name version` from the build card next to a model made by p2e build (vN/model/ beside vN/card.json)."""
    card = model_dir.parent / "card.json"
    if model_dir.name != "model" or not card.is_file():
        return None
    try:
        c = json.loads(card.read_text())
    except (OSError, ValueError):
        return None
    return f"{c.get('name', model_dir.parent.name)} {c.get('version', '')}".strip()
