"""Second stage: small classifiers that look at each person's head and torso and say hard hat or vest, yes or no.

The detector finds people; each person's head region and torso region (the same regions the alert rules use) is cut
out, enlarged to a small square and classified. A far-away hard hat is a few pixels in the full frame but fills the
classifier's input, which is where most misses of the one-stage check come from. Models are exported Ultralytics
classifiers run with OpenVINO, so PyTorch is not needed at run time.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import yaml

from p2e.runtime.rules import region_box

RULE_PARTS = {"no_helmet": ("helmet", "top"), "no_vest": ("vest", "torso")}


def square_crop(frame: np.ndarray, person: np.ndarray, region: str, size: int, pad: float = 0.15) -> np.ndarray | None:
    """Square crop around a body region of a person box, padded, clipped to the frame and resized."""
    x1, y1, x2, y2 = region_box(person, region)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    h, w = frame.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if c - a < 4 or d - b < 4:
        return None
    return cv2.resize(frame[b:d, a:c], (size, size), interpolation=cv2.INTER_LINEAR)


class PartClassifier:
    """One exported yes/no classifier (OpenVINO). `missing(frame, box)` gives the chance the item is absent."""

    def __init__(self, path: str | Path, region: str, threads: int | None = None) -> None:
        import openvino as ov

        path = Path(path)
        xml = path if path.suffix == ".xml" else next(path.glob("*.xml"))
        meta_file = xml.parent / "metadata.yaml"
        meta = yaml.safe_load(meta_file.read_text()) if meta_file.exists() else {}
        names = {int(k): v for k, v in (meta.get("names") or {0: "no", 1: "yes"}).items()}
        self.no_index = next(k for k, v in names.items() if v == "no")
        size = meta.get("imgsz") or [128, 128]
        self.size = int(size[0] if isinstance(size, (list, tuple)) else size)
        self.region = region
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = int(threads)
        self.compiled = core.compile_model(core.read_model(xml), "CPU", cfg)
        self._req = self.compiled.create_infer_request()
        self._lock = threading.Lock()
        self.calls = 0

    def missing(self, frame: np.ndarray, box: np.ndarray) -> float | None:
        im = square_crop(frame, box, self.region, self.size)
        if im is None:
            return None
        x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        with self._lock:
            p = self._req.infer({0: x})[self.compiled.output(0)][0]
        self.calls += 1
        p = np.asarray(p, np.float64).ravel()
        if p.min() < 0 or abs(p.sum() - 1) > 1e-3:  # logits, not probabilities
            p = np.exp(p - p.max())
            p /= p.sum()
        return float(p[self.no_index])


class TwoStage:
    """Hard hat and vest classifiers together, with the decision threshold of each rule."""

    def __init__(self, helmet: str | Path, vest: str | Path, thresholds: dict[str, float] | None = None) -> None:
        self.parts = {"no_helmet": PartClassifier(helmet, "top"), "no_vest": PartClassifier(vest, "torso")}
        self.thresholds = {"no_helmet": 0.5, "no_vest": 0.5, **(thresholds or {})}

    def score(self, frame: np.ndarray, box: np.ndarray, rule: str) -> float | None:
        return self.parts[rule].missing(frame, box)

    def violates(self, frame: np.ndarray, box: np.ndarray, rule: str) -> bool:
        s = self.score(frame, box, rule)
        return s is not None and s >= self.thresholds[rule]
