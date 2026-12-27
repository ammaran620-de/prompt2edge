"""Files shipped inside the package so `p2e demo` works right after `pip install`.

- model/            default detector: YOLO26s, OpenVINO INT8, trained on the Construction-PPE human labels and
                    fine-tuned with the University of Maryland forklift yard frames
- ppe.yaml          its spec: classes, thresholds and safety rules
- model_accurate/   accurate detector: YOLO26m, OpenVINO INT8, same labels (higher accuracy, about half the cameras)
- ppe_accurate.yaml its spec: same rules, thresholds tuned for that model
- twostage/        second stage of the hard hat and vest rules: two small classifiers (YOLO26n-cls, OpenVINO) and
                    their thresholds (twostage.yaml)
- demo.mp4          Intel IoT DevKit sample clip "worker-zone-detection" (CC BY 4.0), 640x360 15 fps
"""
from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).resolve().parent
MODEL = ASSETS / "model"
SPEC = ASSETS / "ppe.yaml"
MODEL_ACCURATE = ASSETS / "model_accurate"
SPEC_ACCURATE = ASSETS / "ppe_accurate.yaml"
DEMO_VIDEO = ASSETS / "demo.mp4"
TWOSTAGE = ASSETS / "twostage"


def resolve(value: str | None, kind: str) -> str:
    """'builtin' (or empty) means the bundled default model / spec, 'accurate' the bundled YOLO26m one, and a
    registry name ('wildlife' or 'wildlife@v2', see p2e.registry) that build's model and spec. Anything else is
    a path."""
    if value in (None, "", "builtin"):
        return str(MODEL if kind == "model" else SPEC)
    if value == "accurate":
        return str(MODEL_ACCURATE if kind == "model" else SPEC_ACCURATE)
    if not Path(value).exists():
        from p2e.registry import find
        hit = find(value)
        if hit is not None:
            return str(hit / "model" if kind == "model" else hit / "spec.yaml")
    return str(value)
