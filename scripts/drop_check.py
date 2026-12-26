"""Why did vest and forklift drop when 98 indoor frames were added (fix 1)?

Scores the installed model and the fix 1 model (both OpenVINO INT8) on the same images and compares them:
  - a paired bootstrap over images (2,000 resamples) gives a 95% interval for the change in each class's AP@50,
    so a drop can be told apart from noise. On the test set this only re-reads the score already reported in
    results/fix1_indoor/compare.json; nothing is chosen or tuned on it.
  - on the 80 validation images only: how the score of each labelled vest and forklift moved between the two
    models, and how many found at the installed thresholds.

    python scripts/drop_check.py --test <construction-ppe>/images/val --val work/human_ppe/images/val \
        --new work/train/edge_indoor/weights/best_int8_openvino_model
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.datasets import CONSTRUCTION_PPE_MAP  # noqa: E402
from p2e.datasets import read_yolo_labels  # noqa: E402
from p2e.evaluate import yolo_predictor  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.metrics import average_precision, box_iou, detection_metrics  # noqa: E402

THRESH = {"person": 0.6, "helmet": 0.35, "vest": 0.25, "forklift": 0.35}  # installed thresholds


def run(pred, images, mapping, names):
    gts, preds = [], []
    for p in images:
        f = cv2.imread(str(p))
        gts.append(read_yolo_labels(p, mapping, names, (f.shape[1], f.shape[0])))
        d = pred([f])[0]
        preds.append((d.boxes, d.scores, d.classes))
    return gts, preds


def image_records(gts, preds, nc):
    """Per image and class: (scores, IoU-0.5 true-positive flags, labelled count), matched as in p2e.metrics."""
    out = []
    for (gb, gc), (pb, ps, pc) in zip(gts, preds):
        row = []
        for c in range(nc):
            g = gb[gc == c]
            m = pc == c
            p, sc = pb[m], ps[m]
            order = np.argsort(-sc)
            p, sc = p[order], sc[order]
            ious = box_iou(p, g)
            used = np.zeros(len(g), bool)
            tp = np.zeros(len(p), bool)
            for k in range(len(p)):
                cand = np.where((ious[k] >= 0.5) & ~used)[0] if len(g) else []
                if len(cand):
                    used[cand[np.argmax(ious[k, cand])]] = True
                    tp[k] = True
            row.append((sc, tp, len(g)))
        out.append(row)
    return out


def ap50(recs, idx, c):
    sc = np.concatenate([recs[i][c][0] for i in idx])
    tp = np.concatenate([recs[i][c][1] for i in idx]).astype(float)
    n = sum(recs[i][c][2] for i in idx)
    if n == 0:
        return None
    if not len(sc):
        return 0.0
    order = np.argsort(-sc, kind="stable")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    return average_precision(ctp / n, ctp / np.maximum(ctp + cfp, 1e-9))


def bootstrap(gts, pa, pb, names, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    nc, k = len(names), len(gts)
    ra, rb = image_records(gts, pa, nc), image_records(gts, pb, nc)
    diffs = {c: [] for c in names + ["all"]}
    for _ in range(n):
        idx = rng.integers(0, k, k)
        da = [ap50(ra, idx, c) for c in range(nc)]
        db = [ap50(rb, idx, c) for c in range(nc)]
        for c in range(nc):
            if da[c] is not None:
                diffs[names[c]].append(db[c] - da[c])
        ok = [c for c in range(nc) if da[c] is not None]
        diffs["all"].append(np.mean([db[c] for c in ok]) - np.mean([da[c] for c in ok]))
    out = {}
    for c, v in diffs.items():
        lo, hi = np.percentile(np.array(v), [2.5, 97.5])
        out[c] = {"interval_95": [round(float(lo), 4), round(float(hi), 4)],
                  "verdict": "worse" if hi < 0 else ("better" if lo > 0 else "within noise")}
    return out


def score_moves(gts, pa, pb, names):
    """For each labelled object, the best score each model gives it (IoU >= 0.5, same class)."""
    out = {}
    for c in ("vest", "forklift", "helmet", "person"):
        ci = names.index(c)
        sa, sb = [], []
        for (gb, gc), A, B in zip(gts, pa, pb):
            g = gb[gc == ci]
            for P, dst in ((A, sa), (B, sb)):
                boxes, scores, cls = P
                m = cls == ci
                if not len(g):
                    continue
                if not m.any():
                    dst.extend([0.0] * len(g))
                    continue
                iou = box_iou(g, boxes[m])
                s = np.where(iou >= 0.5, scores[m][None, :], 0).max(1)
                dst.extend(s.tolist())
        sa, sb = np.array(sa), np.array(sb)
        t = THRESH[c]
        fp = {}
        for name, P in (("before", pa), ("after", pb)):
            n = 0
            for (gb, gc), (boxes, scores, cls) in zip(gts, P):
                keep = (cls == ci) & (scores >= t)
                if not keep.any():
                    continue
                g = gb[gc == ci]
                n += int(keep.sum()) if not len(g) else int((box_iou(boxes[keep], g).max(1) < 0.5).sum())
            fp[name] = n
        out[c] = {"labelled": int(len(sa)),
                  "median_score_before": round(float(np.median(sa)), 3) if len(sa) else None,
                  "median_score_after": round(float(np.median(sb)), 3) if len(sb) else None,
                  "found_at_threshold_before": int((sa >= t).sum()), "found_at_threshold_after": int((sb >= t).sum()),
                  "score_fell_by_0.1_or_more": int((sb <= sa - 0.1).sum()), "score_rose_by_0.1_or_more": int((sb >= sa + 0.1).sum()),
                  "false_boxes_at_threshold": fp}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "drop" / "drop_check.json"))
    a = ap.parse_args(argv)
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    names = spec.class_names
    installed = Path(tempfile.mkdtemp()) / "installed_openvino_model"
    shutil.copytree(MODEL, installed)
    old, new = yolo_predictor(str(installed)), yolo_predictor(a.new)
    ident = {i: n for i, n in enumerate(names)}
    rep = {"what": __doc__.strip().splitlines()[0], "before": "installed default (YOLO26s INT8)",
           "after": "fix 1: + 98 indoor frames (YOLO26s INT8)", "thresholds": THRESH}
    for split, folder, mapping in (("test", a.test, CONSTRUCTION_PPE_MAP), ("val", a.val, ident)):
        imgs = list_images(folder)
        g, pa = run(old, imgs, mapping, names)
        _, pb = run(new, imgs, mapping, names)
        ma, mb = detection_metrics(g, pa, names), detection_metrics(g, pb, names)
        rep[split] = {"images": len(imgs),
                      "ap50": {c: {"before": ma["per_class"][c]["ap50"], "after": mb["per_class"][c]["ap50"],
                                   "labelled": ma["per_class"][c]["gt"]} for c in names},
                      "map50": {"before": ma["map50"], "after": mb["map50"]},
                      "change_interval": bootstrap(g, pa, pb, names)}
        if split == "val":
            rep[split]["score_moves"] = score_moves(g, pa, pb, names)
        print(split, json.dumps(rep[split]["change_interval"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
