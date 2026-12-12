"""The bundled model runs with OpenVINO only (no PyTorch) and finds the worker in the sample clip."""
from __future__ import annotations

import cv2
import numpy as np

from p2e.assets import DEMO_VIDEO, MODEL, SPEC
from p2e.config import load_spec
from p2e.runtime.detector import Detector, OpenVINODetector, decode, filter_by_class, letterbox
from p2e.types import Detections


def test_letterbox_keeps_aspect_and_pads():
    img = np.zeros((360, 640, 3), np.uint8)
    out, r, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3) and r == 1.0 and px == 0 and py == 140


def test_decode_keeps_best_box_per_object():
    # two overlapping candidates for class 1 and one far box for class 0, layout (4 + nc, N)
    boxes = np.array([[100, 100, 50, 50], [102, 101, 50, 50], [400, 400, 40, 40]], np.float32)
    scores = np.array([[0.0, 0.9], [0.0, 0.6], [0.8, 0.0]], np.float32)
    pred = np.concatenate([boxes, scores], 1).T
    b, s, c = decode(pred, conf=0.25, iou=0.5)
    assert len(b) == 2 and set(c.tolist()) == {0, 1} and s.max() == np.float32(0.9)


def test_filter_by_class_uses_each_class_threshold():
    d = Detections(np.zeros((3, 4), np.float32), np.array([0.5, 0.3, 0.2], np.float32), np.array([0, 1, 1]))
    out = filter_by_class(d, [0.6, 0.25])
    assert out.classes.tolist() == [1]


def test_bundled_model_detects_worker_with_ppe():
    spec = load_spec(SPEC)
    det = Detector(MODEL, conf=min(spec.thresholds(0.35)))
    assert isinstance(det, OpenVINODetector)
    cap = cv2.VideoCapture(str(DEMO_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)  # ~13 s in: a worker in hard hat and vest mid-frame
    ok, frame = cap.read()
    assert ok
    d = filter_by_class(det([frame])[0], spec.thresholds(0.35))
    names = {spec.class_names[c] for c in d.classes}
    assert {"person", "helmet", "vest"} <= names


def test_init_writes_a_site_that_loads(tmp_path):
    from argparse import Namespace

    from p2e.cli import cmd_init
    from p2e.runtime.engine import SiteConfig
    site = tmp_path / "site.yaml"
    cmd_init(Namespace(path=str(site), force=False))
    cfg = SiteConfig.load(site)
    assert cfg.shadow is True and cfg.cameras and cfg.model.endswith("model")


def test_dashboard_script_parses(tmp_path):
    """The dashboard is one Python string; a stray escape can break its JavaScript silently."""
    import re
    import shutil
    import subprocess

    import pytest

    from p2e.service import DASHBOARD
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js = tmp_path / "dash.js"
    js.write_text(re.search(r"<script>(.*)</script>", DASHBOARD, re.S).group(1))
    subprocess.run([node, "--check", str(js)], check=True)


def test_accurate_model_detects_and_loads_its_spec(tmp_path):
    """`model: accurate` picks the bundled YOLO26m and its own tuned spec."""
    import cv2

    from p2e.assets import DEMO_VIDEO, MODEL_ACCURATE, SPEC_ACCURATE
    from p2e.runtime.detector import Detector
    from p2e.runtime.engine import SiteConfig

    site = tmp_path / "s.yaml"
    site.write_text(f"model: accurate\ncameras:\n  - id: a\n    source: {DEMO_VIDEO}\n")
    cfg = SiteConfig.load(site)
    assert cfg.model == str(MODEL_ACCURATE) and cfg.spec == str(SPEC_ACCURATE)
    cap = cv2.VideoCapture(str(DEMO_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    ok, frame = cap.read()
    assert ok
    detector = Detector(str(MODEL_ACCURATE), conf=0.25)
    det = detector([frame])[0]
    names = {detector.names[int(c)] for c in det.classes}
    assert {"person", "helmet", "vest"} <= names
