"""Person-level PPE violation scoring on human-labelled images.

Ground truth per labelled person:
  no_vest   = a human 'no_vest' box covers that person's torso       (violation)
  has vest  = a human 'vest' box covers the torso                     (no violation)
  otherwise = unknown (occluded / not labelled) and left out, as the dataset card asks.
Same for helmets with 'no_helmet' / 'helmet' on the head region.

The system flags a predicted person when the rule fires. Flags on people that
match no labelled person at all count as false alarms. People whose status is
unknown are left out on both sides.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from p2e.config import load_spec
from p2e.frames import list_images
from p2e.metrics import box_iou
from p2e.runtime.detector import Detector, filter_by_class
from p2e.runtime.rules import has_item, region_box, overlap_fraction
from p2e.runtime.tracker import Track
from p2e.runtime.verifier import CropVerifier

GT_PERSON, GT_HELMET, GT_VEST, GT_NO_HELMET, GT_NO_VEST = 5, 0, 2, 6, 11
RULES = {"no_vest": ("torso", GT_VEST, GT_NO_VEST), "no_helmet": ("top", GT_HELMET, GT_NO_HELMET)}


def _gt(img_path: Path, w: int, h: int) -> dict[int, np.ndarray]:
    lp = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    by = {}
    for line in lp.read_text().splitlines() if lp.exists() else []:
        c, x, y, bw, bh = line.split()[:5]
        x, y, bw, bh = map(float, (x, y, bw, bh))
        by.setdefault(int(c), []).append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return {k: np.array(v, np.float32) for k, v in by.items()}


def _status(person: np.ndarray, gt: dict, region: str, ok_cls: int, bad_cls: int) -> bool | None:
    reg = region_box(person, region)
    if any(overlap_fraction(b, reg) >= 0.5 for b in gt.get(bad_cls, [])):
        return True
    if any(overlap_fraction(b, reg) >= 0.3 for b in gt.get(ok_cls, [])):
        return False
    return None


def score_rules(images: list[Path], spec, detect, thresholds: list[float], overlaps: dict[str, float],
                verifier: CropVerifier | None = None, cache: dict | None = None, min_height: float = 0.0) -> dict:
    """Person-level counts for each rule. `detect(frame)` returns low-threshold detections;
    `thresholds` are the per-class runtime thresholds applied on top (as the engine does).
    `min_height` (share of frame height) skips people too small to judge, as the engine does; labelled
    violators that small still count as missed."""
    rules = {r.name: r for r in spec.rules}
    counts = {(name, v): {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "false_alarm_unmatched": 0}
              for name in RULES for v in ((False, True) if verifier else (False,))}
    for p in images:
        frame = cv2.imread(str(p))
        h, w = frame.shape[:2]
        gt = _gt(p, w, h)
        raw = cache[p] if cache is not None and p in cache else detect(frame)
        if cache is not None:
            cache[p] = raw
        d = filter_by_class(raw, thresholds)
        tracks = [Track(i, int(c), b, float(s)) for i, (b, s, c) in enumerate(zip(d.boxes, d.scores, d.classes))]
        persons = [t for t in tracks if t.cls == spec.index("person") and (t.box[3] - t.box[1]) >= min_height * h]
        gt_persons = gt.get(GT_PERSON, np.zeros((0, 4), np.float32))
        ious = box_iou(np.stack([t.box for t in persons]) if persons else np.zeros((0, 4), np.float32), gt_persons)
        match = {}
        while ious.size and ious.max() >= 0.5:
            i, j = np.unravel_index(np.argmax(ious), ious.shape)
            match[i] = j
            ious[i, :] = -1
            ious[:, j] = -1
        for name, (region, ok_cls, bad_cls) in RULES.items():
            item_cls = spec.index("vest" if name == "no_vest" else "helmet")
            items = [t.box for t in tracks if t.cls == item_cls]
            truth = [_status(g, gt, region, ok_cls, bad_cls) for g in gt_persons]
            for verify in ((False, True) if verifier else (False,)):
                c = counts[(name, verify)]
                hit_gt = set()
                for i, t in enumerate(persons):
                    flag = not has_item(t.box, items, region, overlaps[name])
                    if flag and verify:
                        flag = verifier.confirm(frame, rules[name], t, tracks)
                    if i in match:
                        j = match[i]
                        hit_gt.add(j)
                        if truth[j] is None:
                            continue
                        c["tp" if flag and truth[j] else "fp" if flag else "fn" if truth[j] else "tn"] += 1
                    elif flag:
                        c["false_alarm_unmatched"] += 1
                for j, tv in enumerate(truth):
                    if tv and j not in hit_gt:
                        c["fn"] += 1  # violator the detector never found
    out = {}
    for (name, verify), c in counts.items():
        fp_all = c["fp"] + c["false_alarm_unmatched"]
        prec = c["tp"] / max(c["tp"] + fp_all, 1)
        rec = c["tp"] / max(c["tp"] + c["fn"], 1)
        out.setdefault(name, {})["with_verifier" if verify else "without_verifier"] = {
            **c, "false_alarms": fp_all, "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4), "violators_in_truth": c["tp"] + c["fn"]}
    return out


def run_rule_eval(work: Path, ppe_dir: Path, spec_path: Path, model: str | None = None, conf: float = 0.35) -> dict:
    """Score the rules on the 200 held-out test images with the spec's own thresholds and overlaps."""
    spec = load_spec(spec_path)
    weights = model or str(work / "train" / "edge_auto" / "weights" / "best.pt")
    thresholds = spec.thresholds(conf)
    det = Detector(weights, imgsz=640, conf=min(thresholds))
    verifier = CropVerifier(det, spec)
    overlaps = {r.name: float(r.params.get("min_overlap", 0.3)) for r in spec.rules if r.name in RULES}
    images = list_images(ppe_dir / "images" / "val")
    out = score_rules(images, spec, lambda f: det([f])[0], thresholds, overlaps, verifier)
    return {"model": Path(weights).name, "thresholds": dict(zip(spec.class_names, thresholds)), "overlaps": overlaps,
            "images": len(images), "rules": out, "definition": __doc__.strip()}
