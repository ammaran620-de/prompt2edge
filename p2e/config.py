"""Detector specs: one YAML file describes a client request end to end.

A spec names the classes to detect, the text prompts the open-vocabulary
teacher uses for each class, the teacher thresholds, and the alert rules that
run on top of the distilled edge detector.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# missing_item: a subject without an item in a region of its box (no hard hat, no vest)
# proximity:    a subject within N of its own heights of another class (person near a forklift)
# presence:     the subject itself is the event (an animal, a vehicle)
# zone_presence: a subject's feet inside the camera's zone (a restricted area)
RULE_KINDS = ("missing_item", "proximity", "presence", "zone_presence")


@dataclass
class ClassSpec:
    name: str
    prompts: list[str]
    teacher_conf: float = 0.25
    conf: float | None = None  # runtime threshold for this class; None = the site's conf


@dataclass
class RuleSpec:
    name: str
    kind: str  # one of RULE_KINDS
    params: dict[str, Any] = field(default_factory=dict)
    min_frames: int = 5        # debounce: condition must hold this many frames ...
    window: int = 8            # ... within this many recent frames
    cooldown_s: float = 30.0   # no repeat alert for the same track inside this time
    verify: bool = True        # run the second-stage verifier before alerting


@dataclass
class DetectorSpec:
    name: str
    classes: list[ClassSpec]
    rules: list[RuleSpec] = field(default_factory=list)
    teacher: str = "yoloe"                # yoloe | yoloworld | grounding_dino | coco
    teacher_weights: str = "yoloe-26x-seg.pt"
    student: str = "yolo26s.pt"
    imgsz: int = 640
    nms_iou: float = 0.6
    # how dashboards talk about this system: title, subject nouns, event word
    display: dict[str, Any] = field(default_factory=dict)

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    def index(self, name: str) -> int:
        return self.class_names.index(name)

    def thresholds(self, default: float) -> list[float]:
        """Per-class runtime confidence thresholds (class order)."""
        return [c.conf if c.conf is not None else default for c in self.classes]


def load_spec(path: str | Path) -> DetectorSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    classes = [ClassSpec(name=c["name"], prompts=list(c.get("prompts") or [c["name"]]),
                         teacher_conf=float(c.get("teacher_conf", 0.25)),
                         conf=float(c["conf"]) if c.get("conf") is not None else None)
               for c in raw["classes"]]
    if len({c.name for c in classes}) != len(classes):
        raise ValueError("Class names in a spec must be unique")
    rules = [RuleSpec(name=r["name"], kind=r["kind"], params=dict(r.get("params") or {}),
                      min_frames=int(r.get("min_frames", 5)), window=int(r.get("window", 8)),
                      cooldown_s=float(r.get("cooldown_s", 30.0)), verify=bool(r.get("verify", True)))
             for r in raw.get("rules") or []]
    spec = DetectorSpec(
        name=raw["name"], classes=classes, rules=rules,
        teacher=raw.get("teacher", "yoloe"),
        teacher_weights=raw.get("teacher_weights", "yoloe-26x-seg.pt"),
        student=raw.get("student", "yolo26s.pt"),
        imgsz=int(raw.get("imgsz", 640)), nms_iou=float(raw.get("nms_iou", 0.6)),
        display=dict(raw.get("display") or {}),
    )
    for rule in spec.rules:
        if rule.kind not in RULE_KINDS:
            raise ValueError(f"Rule {rule.name!r} has unknown kind {rule.kind!r}; use one of {', '.join(RULE_KINDS)}")
        if "polygon" in rule.params:
            from p2e.runtime.rules import check_polygon
            rule.params["polygon"] = check_polygon(rule.params["polygon"], f"Rule {rule.name!r}")
        for key in ("subject", "item", "other"):
            if key in rule.params and rule.params[key] not in spec.class_names:
                raise ValueError(f"Rule {rule.name!r} refers to unknown class {rule.params[key]!r}")
    return spec
