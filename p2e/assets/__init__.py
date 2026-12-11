"""Files shipped inside the package so `p2e demo` works right after `pip install`.

- model/            YOLO26s PPE detector, OpenVINO INT8, trained on the Construction-PPE human labels
- ppe.yaml          detector spec: classes and safety rules for that model
- demo.mp4          Intel IoT DevKit sample clip "worker-zone-detection" (CC BY 4.0), 640x360 15 fps
"""
from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).resolve().parent
MODEL = ASSETS / "model"
SPEC = ASSETS / "ppe.yaml"
DEMO_VIDEO = ASSETS / "demo.mp4"


def resolve(value: str | None, kind: str) -> str:
    """'builtin' (or empty) means the bundled model / spec."""
    if value in (None, "", "builtin"):
        return str(MODEL if kind == "model" else SPEC)
    return str(value)
