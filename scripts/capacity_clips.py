"""Does the default model still serve 8 cameras on one 4-core CPU with alert clips on?

Same test as scripts/capacity.py (640x360 sub-streams at 15 fps, 5 analysed frames a second per camera, p95 delay
under 1 s), run at 8 cameras with the motion gate off and on, once with alert clips off and once on, back to back
on the same machine so the two can be compared.

    python scripts/capacity_clips.py --videos data/substreams --out results/clips/capacity_with_clips.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import MODEL  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402
from scripts.capacity import _run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--cameras", type=int, default=8)
    ap.add_argument("--clips", default="off,on", help="which runs: off, on or off,on")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = ROOT / "p2e" / "assets" / "ppe.yaml"
    videos = sorted(Path(a.videos).glob("*.mp4"))
    det = Detector(str(MODEL), imgsz=640, conf=min(load_spec(spec).thresholds(0.35)))
    out = {"what": __doc__.strip().splitlines()[0], "cameras": a.cameras, "model": Path(MODEL).name, "pass_mark": "every camera >= 4.5 fps, p95 < 1 s",
           "clips": [v.name for v in videos], "seconds_per_level": a.seconds, "levels": []}
    with tempfile.TemporaryDirectory() as d:
        for clips in [c == "on" for c in a.clips.split(",")]:
            for motion in (False, True):
                alerts = Path(d) / "alerts"
                shutil.rmtree(alerts, ignore_errors=True)
                r = _run(str(MODEL), spec, videos, a.cameras, motion, a.seconds, alerts, det, alert_clips=clips)
                r["alert_clips"] = clips
                folder = alerts / "clips"
                r["clips_written"] = len([x for x in folder.glob("*.*") if not x.name.startswith(".")]) if folder.exists() else 0
                out["levels"].append(r)
                print(r, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
