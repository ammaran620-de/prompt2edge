"""Hard-hat and vest alerts on real yard video frames that no model trained on (the three Maryland validation videos).

Every labelled person in these frames wears a white hard hat and a red vest (frames with anyone unlabelled were
dropped, results/maryland/complete.json), so a no_helmet or no_vest alert on a labelled person is a false alarm and
silence is correct. Alerts on a detected person that matches no labelled person are counted apart. Forklifts are
counted per frame: found or missed. Rules and thresholds are the shipped ones (p2e/assets/ppe.yaml), frame by frame,
without the tracker or verifier, so this is the raw per-frame alert rate.

    python scripts/yard_alerts.py --frames work/maryland_gear05/images/val --models installed <model> --out results/finetune/yard_alerts.json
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
from p2e.frames import list_images  # noqa: E402
from p2e.metrics import box_iou  # noqa: E402
from p2e.runtime.detector import Detector, filter_by_class  # noqa: E402
from p2e.runtime.rules import has_item  # noqa: E402


def labels(img: Path, w: int, h: int) -> dict[int, list]:
    lp = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
    by: dict[int, list] = {}
    for line in lp.read_text().splitlines() if lp.exists() else []:
        c, x, y, bw, bh = map(float, line.split()[:5])
        by.setdefault(int(c), []).append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return by


def run(det, spec, frames: list[Path], two=None, pick=None) -> dict:
    thr = spec.thresholds(0.25)
    rules = {r.name: r.params for r in spec.rules if r.kind == "missing_item"}
    P, F = spec.index("person"), spec.index("forklift")
    c = {"frames": len(frames), "person_checks": 0, "false_alarms": {k: 0 for k in rules}, "quiet_correct": 0,
         "alerts_on_unlabelled_people": 0, "labelled_people_not_found": 0,
         "forklift_frames": 0, "forklift_found": 0, "forklift_false_frames": 0}
    for p in frames:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt = labels(p, w, h)
        d = filter_by_class(det([im])[0], thr)
        people = [b for b, k in zip(d.boxes, d.classes) if k == P]
        for name, prm in rules.items():
            prm["_items"] = [b for b, k in zip(d.boxes, d.classes) if k == spec.index(prm["item"])]
        gp = np.array(gt.get(P, []), np.float32).reshape(-1, 4)
        matched = set()
        for b in people:
            iou = box_iou(np.array([b], np.float32), gp)[0] if len(gp) else np.zeros(0)
            j = int(iou.argmax()) if len(iou) and iou.max() >= 0.5 else None
            fired = [n for n, prm in rules.items() if not has_item(b, prm["_items"], prm["region"], float(prm["min_overlap"]))]
            if two is not None:  # second stage, with the setting chosen on validation
                keep = []
                for n in rules:
                    sc = two.score(im, b, n)
                    flag2 = sc is not None and sc >= pick[n]["threshold"]
                    mode = pick[n].get("mode", "two")
                    if (flag2 and n in fired) if mode == "both" else (flag2 or n in fired) if mode == "either" else flag2:
                        keep.append(n)
                fired = keep
            if j is None:
                c["alerts_on_unlabelled_people"] += bool(fired)
                continue
            matched.add(j)
            c["person_checks"] += 1
            for n in fired:
                c["false_alarms"][n] += 1
            c["quiet_correct"] += not fired
        c["labelled_people_not_found"] += len(gp) - len(matched)
        has_f = bool(gt.get(F))
        found_f = bool((d.classes == F).any())
        c["forklift_frames"] += has_f
        c["forklift_found"] += has_f and found_f
        c["forklift_false_frames"] += (not has_f) and found_f
    total = sum(c["false_alarms"].values())
    c["alerts_total"] = total + c["alerts_on_unlabelled_people"]
    c["share_of_checks_quiet"] = round(c["quiet_correct"] / c["person_checks"], 4) if c["person_checks"] else None
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--models", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--helmet", help="with --vest and --pick: also run the two-stage check")
    ap.add_argument("--vest")
    ap.add_argument("--pick")
    a = ap.parse_args(argv)
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    frames = list_images(a.frames)
    rep = {"what": __doc__.strip().splitlines()[0], "frames_folder": a.frames, "results": {}}
    for m in a.models:
        path = m
        if m == "installed":
            path = Path(tempfile.mkdtemp()) / "installed_openvino_model"
            shutil.copytree(MODEL, path)
        rep["results"][m] = run(Detector(path, conf=0.01), spec, frames)
        print(m, json.dumps(rep["results"][m]))
        if a.helmet:
            from p2e.runtime.twostage import TwoStage
            pick = json.loads(Path(a.pick).read_text())["rules"]
            key = m + " + two-stage"
            rep["results"][key] = run(Detector(path, conf=0.01), spec, frames, TwoStage(a.helmet, a.vest), pick)
            print(key, json.dumps(rep["results"][key]))
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
