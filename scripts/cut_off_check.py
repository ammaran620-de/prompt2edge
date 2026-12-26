"""People cut off by the bottom of the frame: how often they appear, and whether the detector finds them.

Two commands:

  sheets   samples each video once per second, runs the installed detector and writes contact sheets with every
           person box drawn (green: above the person threshold, grey: found below it) and the bottom edge marked.
           Boxes that reach the bottom edge are drawn thicker. The sheets are for checking by eye.
  score    reads the by-eye counts (results/zones/cut_off_hand_check.json) and the detections from `sheets`,
           and writes how many cut-off people the detector found.

    python scripts/cut_off_check.py sheets --out /tmp/cutoff
    python scripts/cut_off_check.py score --dets /tmp/cutoff/detections.json --hand results/zones/cut_off_hand_check.json \
        --out results/zones/cut_off_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import resolve  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402
from p2e.runtime.engine import SiteConfig  # noqa: E402
from p2e.runtime.rules import cut_off_at_bottom  # noqa: E402

VIDEOS = {"gate": "docs/demo/media/gate.mp4", "hall": "docs/demo/media/hall.mp4",
          "corridor": "docs/demo/media/corridor.mp4"}
LOW_CONF = 0.25
THUMB_W, COLS, ROWS = 360, 5, 6


def sheets(out: Path, model: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    spec_path, model_path = resolve(model, "spec"), resolve(model, "model")
    spec = load_spec(spec_path)
    cfg = SiteConfig(spec=spec_path, model=model_path, cameras=[])
    person, thr = spec.index("person"), spec.thresholds(cfg.conf)[spec.index("person")]
    det = Detector(model_path, imgsz=cfg.imgsz, conf=LOW_CONF)
    found = {"model": model, "person_threshold": thr, "low_conf": LOW_CONF, "videos": {}}
    for name, rel in VIDEOS.items():
        cap = cv2.VideoCapture(str(ROOT / rel))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames, thumbs = [], []
        for sec in range(int(n / fps)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            d = det([frame])[0]
            boxes = [(b, float(s)) for b, s, c in zip(d.boxes, d.scores, d.classes) if int(c) == person]
            rows = [{"box": [round(float(v), 1) for v in b], "score": round(s, 3),
                     "cut_off": bool(cut_off_at_bottom(b, (w, h)))} for b, s in boxes]
            frames.append({"t": sec, "people": rows})
            img = frame.copy()
            cv2.line(img, (0, h - 3), (w, h - 3), (0, 0, 255), 6)
            for r in rows:
                x1, y1, x2, y2 = map(int, r["box"])
                colour = (0, 220, 0) if r["score"] >= thr else (160, 160, 160)
                cv2.rectangle(img, (x1, y1), (x2, y2), colour, 10 if r["cut_off"] else 4)
                cv2.putText(img, f"{r['score']:.2f}", (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 3)
            th = int(h * THUMB_W / w)
            t = cv2.resize(img, (THUMB_W, th))
            cv2.putText(t, f"{name} {sec}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            thumbs.append(t)
        found["videos"][name] = {"source": rel, "frames": frames}
        per = COLS * ROWS
        for k in range(0, len(thumbs), per):
            chunk = thumbs[k:k + per]
            chunk += [np.zeros_like(thumbs[0])] * (per - len(chunk))
            grid = np.vstack([np.hstack(chunk[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
            cv2.imwrite(str(out / f"{name}_{k // per:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    (out / "detections.json").write_text(json.dumps(found, indent=1))


def score(dets: Path, hand: Path, out: Path) -> None:
    d, h = json.loads(dets.read_text()), json.loads(hand.read_text())
    thr = d["person_threshold"]
    res = {"model": d["model"], "person_threshold": thr, "method": h["method"], "videos": {}}
    tot = {"seconds_checked": 0, "cut_off_people": 0, "found": 0, "found_below_threshold": 0, "missed": 0}
    for name, v in d["videos"].items():
        counts = h["videos"][name]
        rows = []
        for f in v["frames"]:
            want = int(counts.get(str(f["t"]), 0))
            if not want:
                continue
            cut = sorted((p["score"] for p in f["people"] if p["cut_off"]), reverse=True)
            above = sum(s >= thr for s in cut)
            below = sum(s < thr for s in cut)
            got = min(want, above)
            rows.append({"t": f["t"], "cut_off_people": want, "found": got,
                         "found_below_threshold": min(want - got, below), "missed": want - got})
        s = {k: sum(r[k] for r in rows) for k in ("cut_off_people", "found", "found_below_threshold", "missed")}
        s["seconds_checked"] = len(v["frames"])
        res["videos"][name] = {**s, "seconds": rows}
        for k in tot:
            tot[k] += s[k]
    res["total"] = tot
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(tot))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sheets")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--model", default="builtin")
    b = sub.add_parser("score")
    b.add_argument("--dets", type=Path, required=True)
    b.add_argument("--hand", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "sheets":
        sheets(args.out, args.model)
    else:
        score(args.dets, args.hand, args.out)
