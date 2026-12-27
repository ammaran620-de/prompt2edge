"""Alerts on the real videos with tracking and voting: the one-stage check against the two-stage check.

Each video is analysed at 5 frames a second like the running system: detector, tracker, then the rule engine's vote
(a rule must hold in 5 of the last 8 frames of a person, about 1 to 1.6 seconds, with 30 seconds between repeat
alerts for the same person). The vote length is the shipped one and is not tuned here. Four settings are compared:

  one_frame_one_stage   no vote, detector items only
  one_stage             vote on the detector items, then the crop verifier, as the system runs today
  one_frame_two_stage   no vote, two-stage classifiers
  two_stage             vote on the two-stage classifiers (thresholds chosen on validation photos)

Truth is the hand count in scripts/record_wall.py: in the worker-zone clip everyone wears a hard hat and a vest, so
every alert is false; in the hall and corridor clips nobody does, so an alert is right when people are in view, and
each person should get a no-hard-hat and a no-vest alert (caught = distinct tracks alerted per visit, up to the
number of people in that visit).

    python scripts/video_vote_eval.py --videos <sample-videos> --pick results/twostage/val_pick_h160.json \
        --helmet <cls> --vest <cls> --out results/twostage/video_vote.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2e.assets import DEMO_VIDEO, MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector, filter_by_class  # noqa: E402
from p2e.runtime.rules import RuleEngine, violates  # noqa: E402
from p2e.runtime.tracker import IouTracker  # noqa: E402
from p2e.runtime.twostage import TwoStage  # noqa: E402
from p2e.runtime.verifier import CropVerifier  # noqa: E402
from record_wall import TRUTH  # noqa: E402

FPS = 5.0
PPE = ("no_helmet", "no_vest")


def frames(path: Path, seconds: float | None):
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step, i, t = src / FPS, 0, 0.0
    nxt = 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= nxt:
            t = i / src
            if seconds and t > seconds:
                break
            yield t, f
            nxt += step
        i += 1
    cap.release()


def run(video: Path, seconds, det, spec, thr, setting: str, two: TwoStage, pick: dict, verifier) -> list[dict]:
    rules = [r for r in spec.rules if r.name in PPE]
    if setting.startswith("one_frame"):
        rules = [replace(r, window=1, min_frames=1) for r in rules]
    holder = {}

    def judge(rule, track, tracks, wh):
        if "two_stage" not in setting:
            return None
        s = two.score(holder["frame"], track.box, rule.name)
        flag2 = s is not None and s >= pick[rule.name]["threshold"]
        mode = pick[rule.name].get("mode", "two")
        if mode == "two":
            return flag2
        one = violates(rule, spec, track, tracks, wh)
        return (flag2 and one) if mode == "both" else (flag2 or one)

    eng, trk, alerts = RuleEngine(spec, rules, judge=judge), IouTracker(), []
    for t, f in frames(video, seconds):
        holder["frame"] = f
        d = filter_by_class(det([f])[0], thr)
        tracks = trk.update(d.boxes, d.scores, d.classes)
        h, w = f.shape[:2]
        for cand in eng.update(tracks, (w, h), now=t):
            if setting == "one_stage" and verifier is not None and cand.rule.verify:
                if not verifier.confirm(f, cand.rule, cand.track, tracks):
                    eng.reject(cand, 30.0, now=t)
                    continue
            alerts.append({"t": round(t, 2), "rule": cand.rule.name, "track": int(cand.track.track_id)})
    return alerts


def score(alerts: list[dict], truth: dict) -> dict:
    if truth["kind"] == "compliant":
        return {"alerts": len(alerts), "right": 0, "wrong": len(alerts)}
    visits = truth["visits"]
    right = sum(any(a - 0.5 <= x["t"] <= b + 0.5 for a, b, _ in visits) for x in alerts)
    caught = 0
    for a, b, n in visits:
        for rule in PPE:
            tr = {x["track"] for x in alerts if x["rule"] == rule and a - 0.5 <= x["t"] <= b + 0.5}
            caught += min(n, len(tr))
    due = 2 * sum(n for _, _, n in visits)
    return {"alerts": len(alerts), "right": right, "wrong": len(alerts) - right, "violations": due, "caught": caught}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--helmet", required=True)
    ap.add_argument("--vest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="installed", help="'installed' or an OpenVINO model folder")
    ap.add_argument("--conf", help="per-class thresholds, comma separated (default: the installed system's)")
    ap.add_argument("--settings", nargs="+", default=["one_frame_one_stage", "one_stage", "one_frame_two_stage", "two_stage"])
    a = ap.parse_args(argv)
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    thr = spec.thresholds(0.35)
    if a.conf:
        thr = [float(v) for v in a.conf.split(",")]
        assert len(thr) == len(spec.class_names)
    path = Path(a.model)
    if a.model == "installed":
        path = Path(tempfile.mkdtemp()) / "installed_openvino_model"
        shutil.copytree(MODEL, path)
    det = Detector(path, imgsz=640, conf=min(thr))
    verifier = CropVerifier(det, spec, subject_conf=thr)
    two = TwoStage(a.helmet, a.vest)
    pick = json.loads(Path(a.pick).read_text())["rules"]
    vids = {"worker-zone": (DEMO_VIDEO, None),
            "people-detection": (Path(a.videos) / "people-detection.mp4", TRUTH["people-detection"]["loop_s"]),
            "one-by-one-person-detection": (Path(a.videos) / "one-by-one-person-detection.mp4",
                                            TRUTH["one-by-one-person-detection"]["loop_s"])}
    rep = {"what": __doc__.strip().splitlines()[0], "fps": FPS, "vote": {r.name: [r.min_frames, r.window] for r in spec.rules
                                                                        if r.name in PPE}, "settings": {}}
    rep["model"] = a.model if a.model == "installed" else Path(a.model).name
    rep["conf"] = list(thr)
    for setting in a.settings:
        per, tot = {}, {"alerts": 0, "right": 0, "wrong": 0, "violations": 0, "caught": 0}
        t0 = time.perf_counter()
        for name, (vp, secs) in vids.items():
            al = run(vp, secs, det, spec, thr, setting, two, pick, verifier)
            per[name] = {**score(al, TRUTH[name]), "log": al}
            for k in tot:
                tot[k] += per[name].get(k, 0)
        tot["alert_precision"] = round(tot["right"] / max(tot["alerts"], 1), 4)
        tot["violations_caught_share"] = round(tot["caught"] / max(tot["violations"], 1), 4)
        rep["settings"][setting] = {"total": tot, "videos": per, "seconds": round(time.perf_counter() - t0, 1)}
        print(setting, json.dumps(tot), {k: {x: v[x] for x in v if x != "log"} for k, v in per.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
