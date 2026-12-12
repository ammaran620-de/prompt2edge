"""Check every alert in a video-wall recording against the human labels.

Cameras that replay test photos: each alert is matched to the photo on screen at that moment and to the
labelled person under its box. It is right when that person carries the matching "no hard hat" / "no vest"
label. Labelled violators that were on screen and never alerted are counted as missed.

Real videos carry hand-counted truth (scripts/record_wall.py, TRUTH): in the worker-zone clip everyone wears a
hard hat and a vest, so any alert there is a false alarm; in the hall and corridor clips nobody does, so an alert
is right when it falls while people are in view, and each person in view should get both a "no hard hat" and a
"no vest" alert (counted as caught per person, by distinct track).

    python scripts/analyse_wall.py --alerts work/wall_alerts --test-dir data/construction-ppe/images/val
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2e.metrics import box_iou  # noqa: E402
from p2e.runtime.rules import overlap_fraction, region_box  # noqa: E402
from rule_eval import GT_NO_HELMET, GT_NO_VEST, GT_PERSON, _gt  # noqa: E402

GT_FORKLIFT = 10
RULE_GT = {"no_helmet": (GT_NO_HELMET, "top"), "no_vest": (GT_NO_VEST, "torso")}


def letterboxed_gt(p: Path, w_out: int = 640, h_out: int = 360) -> dict[int, np.ndarray]:
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    s = min(w_out / w, h_out / h)
    ox, oy = (w_out - w * s) / 2, (h_out - h * s) / 2
    gt = _gt(p, w, h)
    return {c: np.array([[b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy] for b in boxes], np.float32)
            for c, boxes in gt.items()}


def violators(gt: dict[int, np.ndarray]) -> list[tuple[int, str]]:
    out = []
    for j, pb in enumerate(gt.get(GT_PERSON, [])):
        for rule, (cls, region) in RULE_GT.items():
            if any(overlap_fraction(b, region_box(pb, region)) >= 0.5 for b in gt.get(cls, [])):
                out.append((j, rule))
    return out


def no_ppe_camera(src: dict, truth: dict, cam_alerts: list, t0: float, seconds: float, out_alerts: list,
                  slack: float = 1.5) -> dict:
    loop = truth["loop_s"]
    occ = []  # (start, end, people) of every visit fully inside the recording, in recording time
    k = 0
    while k * loop < seconds:
        for s, e, n in truth["visits"]:
            if k * loop + e <= seconds:
                occ.append((k * loop + s, k * loop + e, n))
        k += 1
    tracks: dict[tuple[int, str], set] = defaultdict(set)
    right = wrong = 0
    for x in cam_alerts:
        t = datetime.fromisoformat(x["at_utc"]).timestamp() - t0
        hit = next((i for i, (s, e, _) in enumerate(occ) if s - slack <= t <= e + slack), None)
        if x["rule"] == "person_near_forklift":
            verdict = "false alarm: no forklift in this clip"
        elif hit is None:
            verdict = "false alarm: nobody in view"
        else:
            verdict = "right"
            tracks[(hit, x["rule"])].add(x["track_id"])
        right += verdict == "right"
        wrong += verdict != "right"
        out_alerts.append({**x, "verdict": verdict, "clip_s": round(t % loop, 1)})
    need = sum(n for _, _, n in occ) * 2  # each person: no hard hat and no vest
    caught = sum(min(n, len(tracks.get((i, r), ()))) for i, (_, _, n) in enumerate(occ) for r in RULE_GT)
    return {"name": src["name"], "kind": "real video, nobody wears PPE", "people_in_view": sum(n for *_, n in occ),
            "ppe_alerts": right + wrong, "right": right, "wrong": wrong,
            "labelled_violations_on_screen": need, "caught": caught, "missed": need - caught}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recording", default=str(ROOT / "results" / "wall_recording.json"))
    ap.add_argument("--alerts", required=True, help="alert folder kept by record_wall.py --keep-alerts")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--hold-s", type=float, default=4.0)
    a = ap.parse_args()
    rec = json.loads(Path(a.recording).read_text())
    t0, scene = rec["engine_started_unix"], Path(rec["scene"])
    alerts = [json.loads(line) for line in (Path(a.alerts) / "alerts.jsonl").read_text().splitlines() if line.strip()]
    sources = {c["id"]: c for c in rec["cameras_sources"]}

    report = {"cameras": {}, "alerts": []}
    for cam_id, src in sources.items():
        cam_alerts = [x for x in alerts if x["camera_id"] == cam_id]
        stem = Path(src["source"]).stem
        lst = scene / f"{stem}.txt"
        truth = src.get("truth") or {}
        if truth.get("kind") == "no_ppe":
            report["cameras"][cam_id] = no_ppe_camera(src, truth, cam_alerts, t0, rec["seconds"], report["alerts"])
            continue
        if not lst.exists():  # the compliant sample video: no labels, all workers wear hard hat and vest
            for x in cam_alerts:
                report["alerts"].append({**x, "verdict": "false alarm", "why": "sample video, every worker wears hard hat and vest"})
            report["cameras"][cam_id] = {"name": src["name"], "kind": "real video, everyone compliant", "alerts": len(cam_alerts),
                                         "right": 0, "wrong": len(cam_alerts)}
            continue
        photos = [Path(a.test_dir) / n for n in lst.read_text().split()]
        gts = [letterboxed_gt(p) for p in photos]
        n = len(photos)
        hits: dict[tuple[int, int, str], int] = defaultdict(int)  # (photo, person, rule) -> alerts
        right = wrong = fork_ok = fork_bad = 0
        for x in cam_alerts:
            t = datetime.fromisoformat(x["at_utc"]).timestamp() - t0
            k_time = int(t // a.hold_s)
            box = np.array(x["box"], np.float32)[None]
            best = (-1.0, None, None)
            for k in (k_time - 1, k_time, k_time + 1):  # 1 s timestamps, so check the neighbours too
                if k < 0:
                    continue
                g = gts[k % n].get(GT_PERSON, np.zeros((0, 4), np.float32))
                if len(g):
                    iou = box_iou(box, g)[0]
                    j = int(np.argmax(iou))
                    if iou[j] > best[0]:
                        best = (float(iou[j]), k % n, j)
            iou, k, j = best
            if x["rule"] == "person_near_forklift":
                ok = k is not None and len(gts[k].get(GT_FORKLIFT, [])) > 0
                fork_ok += ok
                fork_bad += not ok
                verdict = "forklift in labels" if ok else "no forklift in labels"
            elif k is None or iou < 0.3:
                ok, verdict = False, "no labelled person under the box"
            else:
                ok = (j, x["rule"]) in violators(gts[k])
                verdict = "right" if ok else "labelled person is compliant for this rule"
                if ok:
                    hits[(k, j, x["rule"])] += 1
            if x["rule"] != "person_near_forklift":
                right += ok
                wrong += not ok
            report["alerts"].append({**x, "photo": photos[k].name if k is not None else None, "iou": round(iou, 2),
                                     "verdict": verdict})
        shown = min(n, int(rec["seconds"] // a.hold_s))  # photos fully on screen during the recording
        viol = [(k, j, r) for k in range(shown) for j, r in violators(gts[k])]
        caught = sum(1 for v in viol if hits.get(v))
        report["cameras"][cam_id] = {"name": src["name"], "kind": "photo replay", "photos_shown": shown,
                                     "ppe_alerts": right + wrong, "right": right, "wrong": wrong,
                                     "labelled_violations_on_screen": len(viol), "caught": caught,
                                     "missed": len(viol) - caught,
                                     "forklift_alerts": fork_ok + fork_bad, "forklift_in_labels": fork_ok}
    cams = report["cameras"].values()
    ppe_right = sum(c["right"] for c in cams)
    ppe_wrong = sum(c["wrong"] for c in cams)
    viol = sum(c.get("labelled_violations_on_screen", 0) for c in cams)
    caught = sum(c.get("caught", 0) for c in cams)
    report["totals"] = {"ppe_alerts": ppe_right + ppe_wrong, "right": ppe_right, "wrong": ppe_wrong,
                        "precision": round(ppe_right / max(1, ppe_right + ppe_wrong), 3),
                        "labelled_violations_on_screen": viol, "caught": caught,
                        "recall": round(caught / max(1, viol), 3),
                        "forklift_alerts": sum(c.get("forklift_alerts", 0) for c in cams),
                        "forklift_in_labels": sum(c.get("forklift_in_labels", 0) for c in cams),
                        "verdicts": dict(Counter(x["verdict"] for x in report["alerts"]))}
    (ROOT / "results" / "wall_analysis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"cameras": report["cameras"], "totals": report["totals"]}, indent=1))


if __name__ == "__main__":
    main()
