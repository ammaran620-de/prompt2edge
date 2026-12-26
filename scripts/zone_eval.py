"""Score the restricted-area alert on a recorded video against a hand count.

The video runs through the same steps as the installed system (5 analysed frames per second, per-class
thresholds, tracker, rule debounce, zoomed second look) with one camera that runs only `restricted_area`.
Each alert is matched to the hand count:
  correct      the alert comes while a counted person is in the zone (1 s slack each side), first for that person
  duplicate    a second alert for a person already alerted
  false alarm  the alert comes while nobody counted is in the zone
  miss         a counted entry with no alert

    python scripts/zone_eval.py --labels results/zones/hall_hand_count.json --out results/zones/hall_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import resolve  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector, filter_by_class  # noqa: E402
from p2e.runtime.engine import CameraConfig, CameraState, SiteConfig, check_cameras  # noqa: E402
from p2e.runtime.rules import feet_point  # noqa: E402
from p2e.runtime.verifier import CropVerifier  # noqa: E402

SLACK_S = 1.0


def run(video: Path, zone: list, model: str, fps: float, verify: bool, on_frame=None) -> tuple[list[dict], dict]:
    """`on_frame(t, frame, tracks, alerts_so_far, analysed)` is called for every video frame (for recording a clip)."""
    spec_path, model_path = resolve(model, "spec"), resolve(model, "model")
    spec = load_spec(spec_path)
    cfg = SiteConfig(spec=spec_path, model=model_path, cameras=[])
    thresholds = spec.thresholds(cfg.conf)
    det = Detector(model_path, imgsz=cfg.imgsz, conf=min(thresholds))
    ver = CropVerifier(det, spec, crop_imgsz=cfg.verify_imgsz, subject_conf=thresholds) if verify else None
    cam = CameraConfig(id="hall", source=str(video), rules=["restricted_area"], zones={"restricted_area": zone})
    check_cameras([cam], spec)
    state = CameraState(cam, spec, cfg)
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    alerts, candidates, rejected, i = [], 0, 0, 0
    next_t = 0.0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / vfps
        i += 1
        if t + 1e-9 < next_t:
            if on_frame:
                on_frame(t, frame, None, alerts, False)
            continue
        next_t += 1.0 / fps
        h, w = frame.shape[:2]
        tracks = state.tracker.update(*_arrays(filter_by_class(det([frame])[0], thresholds)))
        for cand in state.rules.update(tracks, (w, h), now=t):
            candidates += 1
            if ver is not None and not ver.confirm(frame, cand.rule, cand.track, tracks):
                rejected += 1
                state.rules.reject(cand, cfg.retry_after_reject_s, now=t)
                continue
            fx, fy = feet_point(cand.track.box, (w, h))
            alerts.append({"t": round(t, 2), "track": cand.track.track_id, "feet": [round(fx, 3), round(fy, 3)],
                           "box": [round(float(v), 1) for v in cand.track.box]})
        if on_frame:
            on_frame(t, frame, (tracks, state), alerts, True)
    return alerts, {"candidates": candidates, "rejected_by_second_look": rejected}


def _arrays(d):
    return d.boxes, d.scores, d.classes


def score(alerts: list[dict], people: list[dict]) -> dict:
    entries = [p for p in people if p["enters"]]
    hit: dict[str, dict] = {}
    rows = []
    for a in alerts:
        live = [p for p in entries if p["in_zone"][0] - SLACK_S <= a["t"] <= p["in_zone"][1] + SLACK_S]
        fresh = [p for p in live if p["id"] not in hit]
        if fresh:
            p = min(fresh, key=lambda p: p["in_zone"][0])
            hit[p["id"]] = a
            rows.append({**a, "result": "correct", "person": p["id"], "delay_s": round(a["t"] - p["in_zone"][0], 2)})
        elif live:
            rows.append({**a, "result": "duplicate"})
        else:
            rows.append({**a, "result": "false_alarm"})
    return {"entries": len(entries), "people_outside": len(people) - len(entries),
            "correct": sum(r["result"] == "correct" for r in rows),
            "duplicates": sum(r["result"] == "duplicate" for r in rows),
            "false_alarms": sum(r["result"] == "false_alarm" for r in rows),
            "misses": [p["id"] for p in entries if p["id"] not in hit], "alerts": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", default="builtin", help="builtin or accurate")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = json.loads(Path(a.labels).read_text())
    alerts, stats = run(ROOT / lab["video"], lab["zone"], a.model, a.fps, not a.no_verify)
    res = {"video": lab["video"], "model": a.model, "analysis_fps": a.fps, "second_look": not a.no_verify,
           **stats, **score(alerts, lab["people"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "alerts"}, indent=2))


if __name__ == "__main__":
    main()
