"""Alert clips on a real run, and what keeping them costs.

    python scripts/clip_check.py --seconds 45 --out results/clips/clip_check.json

1. Live run: the gate demo video plays in real time through the installed engine (default model, second look
   on) with one camera that runs only the restricted-area rule, using the hand-counted zone. Every alert should
   come with a clip from 5 s before to 5 s after; the clip's length and frame count are read back from the file.
2. Cost: the time to keep one frame (JPEG encoding at the camera's size) and the time to write one clip.
   Times are on this machine.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.runtime.clips import ClipRecorder, default_format  # noqa: E402
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig  # noqa: E402

VIDEO = "docs/demo/media/gate.mp4"
LABELS = "results/zones/gate_hand_count.json"


def read_back(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    frames = 0
    while cap.read()[0]:
        frames += 1
    return {"file": path.name, "bytes": path.stat().st_size, "frames": frames or n, "fps": round(fps, 2),
            "seconds": round((frames or n) / fps, 2) if fps else None}


def live(seconds: float, work: Path) -> dict:
    lab = json.loads((ROOT / LABELS).read_text())
    cfg = SiteConfig(spec="builtin", model="builtin", alerts_dir=str(work / "alerts"),
                     cameras=[CameraConfig(id="gate", source=str(ROOT / VIDEO), rules=["restricted_area"],
                                           zones={"restricted_area": lab["zone"]})])
    from p2e.assets import resolve
    cfg.spec, cfg.model = resolve("builtin", "spec"), resolve("builtin", "model")
    eng = Engine(cfg).start()
    t0 = time.monotonic()
    time.sleep(seconds)
    eng.stop()  # writes any clip still waiting for its last seconds
    alerts = list(reversed(eng.sink.store.query()))
    rows = []
    for a in alerts:
        p = work / "alerts" / "clips" / (a["clip"] or "")
        rows.append({"alert_at_s": None, "rule": a["rule"], "clip": read_back(p) if a["clip"] and p.is_file() else None})
    return {"video": VIDEO, "ran_for_s": round(time.monotonic() - t0, 1), "format": eng.clips["gate"].fmt,
            "alerts": len(alerts), "alerts_with_a_clip": sum(1 for r in rows if r["clip"]), "clips": rows,
            "clip_files": sorted(x.name for x in (work / "alerts" / "clips").glob("*") if not x.name.startswith("."))}


def cost(work: Path) -> dict:
    cap = cv2.VideoCapture(str(ROOT / VIDEO))
    frames = []
    while len(frames) < 100:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    out = {}
    for fmt in sorted({"webm", default_format()}):
        rec = ClipRecorder(work / f"cost_{fmt}", fps=5, fmt=fmt, background=False)
        t = time.perf_counter()
        for i, f in enumerate(frames):
            rec.push(i * 0.2, f)  # every frame kept
        keep_ms = (time.perf_counter() - t) * 1000 / len(frames)
        rec.start("c", (len(frames) - 1) * 0.2 - 5.0)
        t = time.perf_counter()
        rec.flush()
        write_ms = (time.perf_counter() - t) * 1000
        out[fmt] = {"frame_size": f"{frames[0].shape[1]}x{frames[0].shape[0]}", "keep_one_frame_ms": round(keep_ms, 2),
                    "write_one_10s_clip_ms": round(write_ms, 1),
                    "clip_bytes": (work / f"cost_{fmt}" / f"c.{fmt}").stat().st_size,
                    "buffer_bytes_per_camera": sum(len(b) for _, b in rec._buf)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", help="copy the clips here as well")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        res = {"live": live(a.seconds, work), "cost": cost(work), "cpu": __import__("platform").processor() or "unknown"}
        if a.keep:
            Path(a.keep).mkdir(parents=True, exist_ok=True)
            for x in (work / "alerts" / "clips").glob("*.*"):
                if not x.name.startswith("."):
                    (Path(a.keep) / x.name).write_bytes(x.read_bytes())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
