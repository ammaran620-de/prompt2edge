"""Person-level hard hat and vest alerts: the one-stage check against the two-stage check, on one image set.

Truth and counting are those of scripts/rule_eval.py (explicit no_helmet / no_vest labels; people with no label for a
part are left out; violators the detector never finds count as misses). The one-stage check flags a person when no
detected hard hat or vest overlaps the head or torso region. The two-stage check flags a person when the part
classifier gives the item a "missing" score at or above its threshold.

  pick  runs on the validation images, sweeps each rule's threshold and how the two checks combine (classifier
        alone, both must flag, either may flag) and keeps the setting with the best F1.
  test  runs once on the 200 test images with the thresholds from pick.

    python scripts/twostage_eval.py pick --images <val images> --model installed --helmet <cls> --vest <cls> --out results/twostage/val_pick.json
    python scripts/twostage_eval.py test --images <test images> --model installed --helmet <cls> --vest <cls> --pick results/twostage/val_pick.json --out results/twostage/test.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.metrics import box_iou  # noqa: E402
from p2e.runtime.detector import Detector, filter_by_class  # noqa: E402
from p2e.runtime.rules import has_item  # noqa: E402
from p2e.runtime.tiles import TiledDetector  # noqa: E402
from p2e.runtime.twostage import TwoStage  # noqa: E402

spec_ = importlib.util.spec_from_file_location("rule_eval", ROOT / "scripts" / "rule_eval.py")
re_ = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(re_)


def collect(images, det, spec, two: TwoStage, person_conf: float | None = None) -> list[dict]:
    """Per labelled-or-detected person: truth per rule, one-stage flag, two-stage score."""
    thr = spec.thresholds(0.35)
    if person_conf is not None:
        thr[spec.index("person")] = person_conf
    overl = {r.name: float(r.params.get("min_overlap", 0.3)) for r in spec.rules if r.name in re_.RULES}
    P = spec.index("person")
    rows, t_two, n_two, t_det = [], 0.0, 0, 0.0
    for p in images:
        frame = cv2.imread(str(p))
        h, w = frame.shape[:2]
        gt = re_._gt(p, w, h)
        t0 = time.perf_counter()
        d = filter_by_class(det([frame])[0], thr)
        t_det += time.perf_counter() - t0
        persons = [b for b, c in zip(d.boxes, d.classes) if c == P]
        gtp = gt.get(re_.GT_PERSON, np.zeros((0, 4), np.float32))
        ious = box_iou(np.stack(persons) if persons else np.zeros((0, 4), np.float32), gtp)
        match = {}
        while ious.size and ious.max() >= 0.5:
            i, j = np.unravel_index(np.argmax(ious), ious.shape)
            match[i] = j
            ious[i, :] = -1
            ious[:, j] = -1
        for name, (region, ok_cls, bad_cls) in re_.RULES.items():
            items = [b for b, c in zip(d.boxes, d.classes) if c == spec.index("vest" if name == "no_vest" else "helmet")]
            truth = [re_._status(g, gt, region, ok_cls, bad_cls) for g in gtp]
            hit = set()
            for i, b in enumerate(persons):
                one = not has_item(b, items, region, overl[name])
                t = time.perf_counter()
                s = two.score(frame, b, name)
                t_two += time.perf_counter() - t
                n_two += 1
                j = match.get(i)
                if j is not None:
                    hit.add(j)
                rows.append({"rule": name, "truth": None if j is None else truth[j], "matched": j is not None,
                             "one": one, "two": s})
            for j, tv in enumerate(truth):
                if tv and j not in hit:
                    rows.append({"rule": name, "truth": True, "matched": False, "missed_by_detector": True})
    return rows, (1000 * t_two / max(n_two, 1)), 1000 * t_det / max(len(images), 1), n_two / max(len(images), 1) / 2


def count(rows, rule, flag) -> dict:
    c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "false_alarm_unmatched": 0}
    for r in rows:
        if r["rule"] != rule:
            continue
        if r.get("missed_by_detector"):
            c["fn"] += 1
            continue
        f = flag(r)
        if not r["matched"]:
            c["false_alarm_unmatched"] += bool(f)
            continue
        if r["truth"] is None:
            continue
        c["tp" if f and r["truth"] else "fp" if f else "fn" if r["truth"] else "tn"] += 1
    fa = c["fp"] + c["false_alarm_unmatched"]
    prec = c["tp"] / max(c["tp"] + fa, 1)
    rec = c["tp"] / max(c["tp"] + c["fn"], 1)
    return {**c, "false_alarms": fa, "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4), "violators_in_truth": c["tp"] + c["fn"]}


def two_flag(t, mode="two"):
    def f(r):
        two = r.get("two") is not None and r["two"] >= t
        return two if mode == "two" else (two and r["one"]) if mode == "both" else (two or r["one"])
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pick", "test"])
    ap.add_argument("--images", required=True, nargs="+", help="image files or one folder")
    ap.add_argument("--model", default="installed")
    ap.add_argument("--helmet", required=True)
    ap.add_argument("--vest", required=True)
    ap.add_argument("--pick")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", default="", help="tile layout such as 2x2 or top:1x2 (empty: full frame only)")
    ap.add_argument("--person-conf", type=float, default=None, help="person threshold (default: the shipped one)")
    a = ap.parse_args(argv)
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    path = a.model
    if a.model == "installed":
        path = Path(tempfile.mkdtemp()) / "installed_openvino_model"
        shutil.copytree(MODEL, path)
    images = sorted(Path(a.images[0]).glob("*.jpg")) if len(a.images) == 1 and Path(a.images[0]).is_dir() \
        else [Path(p) for p in a.images]
    det = Detector(path, imgsz=640, conf=min(spec.thresholds(0.35) + ([a.person_conf] if a.person_conf else [])))
    if a.tiles:
        det = TiledDetector(det, a.tiles)
    two = TwoStage(a.helmet, a.vest)
    rows, ms, det_ms, people = collect(images, det, spec, two, a.person_conf)
    rep = {"what": __doc__.strip().splitlines()[0], "images": len(images), "detector": str(a.model),
           "helmet_classifier": a.helmet, "vest_classifier": a.vest, "classifier_ms_per_crop": round(ms, 2),
           "tiles": a.tiles or None, "person_conf": a.person_conf, "detector_ms_per_frame": round(det_ms, 1),
           "people_per_frame": round(people, 2), "rules": {}}
    for rule in re_.RULES:
        one = count(rows, rule, lambda r: r["one"])
        if a.cmd == "pick":
            sweep = {(m, round(t, 2)): count(rows, rule, two_flag(t, m))
                     for m in ("two", "both", "either") for t in np.arange(0.05, 0.96, 0.05)}
            best = max(sweep, key=lambda k: (sweep[k]["f1"], k[0] == "two", -abs(k[1] - 0.5)))
            rep["rules"][rule] = {"one_stage": one, "two_stage": sweep[best], "mode": best[0], "threshold": best[1],
                                  "detector_misses": sum(1 for r in rows if r["rule"] == rule and r.get("missed_by_detector")),
                                  "sweep": {f"{k[0]} {k[1]}": {x: v[x] for x in ("precision", "recall", "f1")}
                                            for k, v in sweep.items()}}
        else:
            picked = json.loads(Path(a.pick).read_text())
            chosen = picked["rules"][rule]
            t, m = chosen["threshold"], chosen.get("mode", "two")
            rep["rules"][rule] = {"one_stage": one, "two_stage": count(rows, rule, two_flag(t, m)), "mode": m,
                                  "threshold": t,
                                  "detector_misses": sum(1 for r in rows if r["rule"] == rule and r.get("missed_by_detector"))}
        print(rule, "one", one["precision"], one["recall"], one["f1"], "| two", rep["rules"][rule]["two_stage"]["precision"],
              rep["rules"][rule]["two_stage"]["recall"], rep["rules"][rule]["two_stage"]["f1"], "t", rep["rules"][rule]["threshold"], rep["rules"][rule]["mode"], "det misses", rep["rules"][rule]["detector_misses"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
