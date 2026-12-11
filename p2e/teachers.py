"""Open-vocabulary teachers that turn text prompts into boxes.

Every teacher returns detections in the spec's own class indices, so the rest of
the pipeline never sees prompt wording. Several prompts can point at one class;
their boxes are merged with class-wise NMS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision

from p2e.config import DetectorSpec


@dataclass
class Detections:
    boxes: np.ndarray   # (N, 4) xyxy in pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) int, spec class index

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def __len__(self) -> int:
        return int(self.scores.shape[0])


def merge_prompts(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                  spec: DetectorSpec) -> Detections:
    """Apply per-class teacher thresholds, then class-wise NMS across prompt variants."""
    if boxes.size == 0:
        return Detections.empty()
    keep_conf = np.array([scores[i] >= spec.classes[int(c)].teacher_conf for i, c in enumerate(classes)], bool)
    boxes, scores, classes = boxes[keep_conf], scores[keep_conf], classes[keep_conf]
    if boxes.size == 0:
        return Detections.empty()
    keep = torchvision.ops.batched_nms(torch.as_tensor(boxes, dtype=torch.float32),
                                       torch.as_tensor(scores, dtype=torch.float32),
                                       torch.as_tensor(classes, dtype=torch.int64), spec.nms_iou).numpy()
    return Detections(boxes[keep].astype(np.float32), scores[keep].astype(np.float32), classes[keep].astype(np.int64))


class Teacher:
    name = "base"

    def __init__(self, spec: DetectorSpec, device: str | None = None) -> None:
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prompts: list[str] = []
        self.prompt_class: list[int] = []
        for ci, c in enumerate(spec.classes):
            for p in c.prompts:
                self.prompts.append(p)
                self.prompt_class.append(ci)

    def predict(self, images: list[np.ndarray]) -> list[Detections]:  # BGR uint8 images
        raise NotImplementedError


class YoloWorldTeacher(Teacher):
    """YOLO-World v2 via Ultralytics. Weights are fetched from GitHub releases."""

    name = "yoloworld"

    def __init__(self, spec: DetectorSpec, device: str | None = None, imgsz: int | None = None) -> None:
        super().__init__(spec, device)
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(spec.teacher_weights)
        self.model.set_classes(self.prompts)
        self.imgsz = imgsz or max(spec.imgsz, 640)
        self.floor = min(c.teacher_conf for c in spec.classes)

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        results = self.model.predict(images, imgsz=self.imgsz, conf=self.floor, iou=0.7,
                                     device=self.device, verbose=False, half=self.device != "cpu")
        out = []
        for r in results:
            b = r.boxes
            prompt_idx = b.cls.cpu().numpy().astype(int)
            classes = np.array([self.prompt_class[i] for i in prompt_idx], np.int64)
            out.append(merge_prompts(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), classes, self.spec))
        return out


class YoloeTeacher(Teacher):
    """YOLOE (Ultralytics) with text prompts. Its text encoder (MobileCLIP) and
    weights come from Ultralytics' GitHub releases, and it runs on CPU."""

    name = "yoloe"

    def __init__(self, spec: DetectorSpec, device: str | None = None, imgsz: int | None = None) -> None:
        super().__init__(spec, device)
        from ultralytics import YOLOE

        self.model = YOLOE(spec.teacher_weights)
        self.model.set_classes(self.prompts, self.model.get_text_pe(self.prompts))
        self.imgsz = imgsz or max(spec.imgsz, 640)
        self.floor = min(c.teacher_conf for c in spec.classes)

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        results = self.model.predict(images, imgsz=self.imgsz, conf=self.floor, iou=0.7,
                                     device=self.device, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            prompt_idx = b.cls.cpu().numpy().astype(int)
            classes = np.array([self.prompt_class[i] for i in prompt_idx], np.int64)
            out.append(merge_prompts(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), classes, self.spec))
        return out


class GroundingDinoTeacher(Teacher):
    """Grounding DINO through Hugging Face transformers (slower, often more precise)."""

    name = "grounding_dino"

    def __init__(self, spec: DetectorSpec, device: str | None = None,
                 model_id: str = "IDEA-Research/grounding-dino-base") -> None:
        super().__init__(spec, device)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.text = " . ".join(p.lower() for p in self.prompts) + " ."
        self.floor = min(c.teacher_conf for c in spec.classes)

    def _phrase_class(self, phrase: str) -> int | None:
        phrase = phrase.strip().lower()
        best, best_len = None, 0
        for p, ci in zip(self.prompts, self.prompt_class):
            p = p.lower()
            if (p in phrase or phrase in p) and len(p) > best_len:
                best, best_len = ci, len(p)
        return best

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        from PIL import Image

        pil = [Image.fromarray(im[:, :, ::-1]) for im in images]
        inputs = self.processor(images=pil, text=[self.text] * len(pil), return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        sizes = [im.shape[:2] for im in images]
        post = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.floor, text_threshold=self.floor, target_sizes=sizes)
        out = []
        for r in post:
            labels = r.get("text_labels", r.get("labels"))
            cls, keep = [], []
            for i, phrase in enumerate(labels):
                ci = self._phrase_class(str(phrase))
                if ci is not None:
                    cls.append(ci)
                    keep.append(i)
            if not keep:
                out.append(Detections.empty())
                continue
            out.append(merge_prompts(r["boxes"][keep].cpu().numpy(), r["scores"][keep].cpu().numpy(),
                                     np.array(cls, np.int64), self.spec))
        return out


class CocoTeacher(Teacher):
    """Offline stand-in for tests: a COCO YOLO that only knows COCO class names.

    Prompts that are not COCO names are ignored. It exists so the full pipeline
    can be tested without open-vocabulary weights; it is not a real teacher.
    """

    name = "coco"

    def __init__(self, spec: DetectorSpec, device: str | None = None, weights: str = "yolo11n.pt") -> None:
        super().__init__(spec, device)
        from ultralytics import YOLO

        self.model = YOLO(weights)
        coco = {v: k for k, v in self.model.names.items()}
        self.map = {coco[p]: ci for p, ci in zip(self.prompts, self.prompt_class) if p in coco}
        self.floor = min(c.teacher_conf for c in spec.classes)

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        results = self.model.predict(images, conf=self.floor, device=self.device, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            idx = [i for i, c in enumerate(b.cls.cpu().numpy().astype(int)) if c in self.map]
            if not idx:
                out.append(Detections.empty())
                continue
            classes = np.array([self.map[int(b.cls[i])] for i in idx], np.int64)
            out.append(merge_prompts(b.xyxy.cpu().numpy()[idx], b.conf.cpu().numpy()[idx], classes, self.spec))
        return out


TEACHERS = {"yoloe": YoloeTeacher, "yoloworld": YoloWorldTeacher, "grounding_dino": GroundingDinoTeacher, "coco": CocoTeacher}


def build_teacher(spec: DetectorSpec, name: str | None = None, device: str | None = None) -> Teacher:
    key = name or spec.teacher
    if key not in TEACHERS:
        raise ValueError(f"Unknown teacher {key!r}; choose from {sorted(TEACHERS)}")
    return TEACHERS[key](spec, device=device)
