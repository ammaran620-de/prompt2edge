"""Record the video wall while the real engine runs on several cameras.

The engine, rules, second look and alerts run exactly as in `p2e serve`; this script only adds a loop that
draws the wall (p2e/runtime/wall.py) a few times a second and writes it to a video, plus a few stills.

    python scripts/record_wall.py --videos work/sample-videos --scene work/scene --seconds 140

Cameras: three real CCTV-style videos from Intel's sample-videos library (CC BY 4.0,
https://github.com/intel-iot-devkit/sample-videos) and one camera that replays labelled test photos.
The people in each real video were counted by hand (TRUTH below) so scripts/analyse_wall.py can check every alert.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.assets import DEMO_VIDEO  # noqa: E402
from p2e.runtime.engine import Engine, SiteConfig  # noqa: E402
from p2e.runtime.wall import H, W, render  # noqa: E402


# Hand-counted from 1-second contact sheets of each clip. Windows are seconds into the clip, with people in view.
TRUTH = {
    "worker-zone": {"kind": "compliant", "note": "every worker wears a hard hat and a vest"},
    "people-detection": {"kind": "no_ppe", "loop_s": 49.7, "note": "office hall, nobody wears a hard hat or vest",
                         "visits": [[1.5, 7.5, 1], [14.5, 20.5, 2], [28.5, 35.5, 3], [43.5, 47.0, 1]]},
    "one-by-one-person-detection": {"kind": "no_ppe", "loop_s": 139.4, "note": "corridor, one person at a time, no PPE",
                                    "visits": [[6, 19, 1], [21, 44, 1], [51, 69, 1], [71, 89, 1], [91, 119, 1],
                                               [121, 139.4, 1]]},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="accurate", help="builtin, accurate, or a model folder")
    ap.add_argument("--videos", default=str(ROOT / "work" / "sample-videos"),
                    help="clone of github.com/intel-iot-devkit/sample-videos")
    ap.add_argument("--scene", default=str(ROOT / "work" / "scene"), help="folder with site_replay_*.mp4 (scripts/make_scene.py)")
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--fps", type=float, default=5.0, help="wall frames per second in the video")
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "wall"))
    ap.add_argument("--stills", default="25,50,75", help="seconds at which to save PNG stills")
    ap.add_argument("--keep-alerts", default=None, help="copy the alert log and snapshots here (for scripts/analyse_wall.py)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="p2e_wall_"))
    replays = sorted(Path(a.scene).glob("site_replay_*.mp4"))
    vids = Path(a.videos)
    cams = [{"id": "gate-01", "name": "Gate · worker zone", "source": str(DEMO_VIDEO), "truth": TRUTH["worker-zone"]},
            {"id": "hall-02", "name": "Entry hall", "source": str(vids / "people-detection.mp4"),
             "truth": TRUTH["people-detection"]},
            {"id": "corridor-03", "name": "Corridor", "source": str(vids / "one-by-one-person-detection.mp4"),
             "truth": TRUTH["one-by-one-person-detection"]},
            {"id": "test-04", "name": "Test photos · labelled", "source": str(replays[0]), "truth": {"kind": "photo_replay"}}]
    for c in cams:
        if not Path(c["source"]).is_file():
            sys.exit(f"missing {c['source']}: clone https://github.com/intel-iot-devkit/sample-videos to --videos")
    site = work / "site.yaml"
    site.write_text(json.dumps({"spec": "builtin", "model": a.model, "shadow": True, "alerts_dir": str(work / "alerts"),
                                "cameras": [{k: v for k, v in c.items() if k != "truth"} for c in cams]}))
    cfg = SiteConfig.load(site)
    eng = Engine(cfg).start()
    started_utc = time.time()

    raw = work / "wall_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    stills = sorted(float(s) for s in a.stills.split(",") if s)
    period = 1.0 / a.fps
    t0 = time.monotonic()
    n = 0
    try:
        while (el := time.monotonic() - t0) < a.seconds:
            frame = render(eng)
            vw.write(frame)
            n += 1
            while stills and el >= stills[0]:
                cv2.imwrite(str(out / f"wall_{int(stills.pop(0)):03d}s.png"), frame)
            time.sleep(max(0.0, t0 + n * period - time.monotonic()))
    finally:
        vw.release()
        status = eng.status()
        eng.stop()

    mp4 = out / "wall.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "24", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
    summary = {"engine_started_unix": round(started_utc, 3), "scene": str(Path(a.scene).resolve()),
               "cameras_sources": cams, "seconds": round(a.seconds, 1), "wall_frames": n, "model": status["model"], "inference_ms_p50": status["inference_ms_p50"],
               "verifier_checked": status["verifier_checked"], "verifier_rejected": status["verifier_rejected"],
               "cameras": [{k: c[k] for k in ("id", "name", "served_fps_10s", "latency_ms_p95", "alerts", "candidates")}
                           for c in status["cameras"]],
               "alerts": eng.sink.recent,
               "note": "Cameras 1-3 are real sample videos (Intel sample-videos, CC BY 4.0); camera 4 replays held-out "
                       "Construction-PPE test photos (4 s each), picked from the human labels only. Shadow mode, so "
                       "nothing was sent."}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "wall_recording.json").write_text(json.dumps(summary, indent=2))
    if a.keep_alerts:
        shutil.copytree(work / "alerts", a.keep_alerts, dirs_exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "alerts"}, indent=1), f"\nalerts: {len(summary['alerts'])}")


if __name__ == "__main__":
    main()
