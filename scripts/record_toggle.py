"""Record the dashboard toggle: the site-safety system and the wildlife system running side by side.

Both engines run at once, as in `p2e serve --showcase bundled`. Every frame of the video is the image the
service sends for /wall.jpg?system=<key> (service.wall_image), so the recording is the operator screen itself,
switching systems with the toggle at the top.

    python scripts/record_toggle.py --videos work/sample-videos --scene work/scene

Afterwards every wildlife sighting is checked against the human label of the photo on screen: its snapshot is
matched to the feed's photos, and the photo's label comes from the dataset's test split (samples.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e import service, showcase  # noqa: E402
from p2e.assets import DEMO_VIDEO  # noqa: E402
from p2e.frames import list_images  # noqa: E402
from p2e.runtime.engine import Engine, SiteConfig  # noqa: E402
from p2e.runtime.wall import H, W  # noqa: E402


def thumb(img: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)


def check_sightings(wild: Engine, alerts_dir: Path) -> dict:
    """Match each sighting's snapshot to the photo its feed was showing; compare classes with the human label."""
    truth = json.loads((showcase.BUNDLED / "samples.json").read_text())["photos"]
    samples = list_images(showcase.BUNDLED / "samples")
    feeds = {f"feed-{k + 1}": samples[k::4] for k in range(4)}  # the order showcase.make_feeds uses
    ref = {p.name: thumb(showcase._letterbox(cv2.imread(str(p)))) for p in samples}
    rows, right, seen_right = [], 0, set()
    for a in wild.sink.store.query(limit=1000):
        snap = cv2.imread(str(alerts_dir / "snapshots" / a["snapshot"]))
        t = thumb(snap)
        photo = min(feeds[a["camera_id"]], key=lambda p: float(np.abs(ref[p.name] - t).mean())).name
        want = truth[photo]["class"]
        got = a["rule"].removesuffix("_seen")
        ok = got == want
        right += ok
        if ok:
            seen_right.add(photo)
        rows.append({"camera": a["camera_id"], "at_utc": a["at_utc"], "sighting": got, "photo": photo, "label": want, "right": ok})
    n = len(rows)
    return {"sightings": n, "right": right, "precision": round(right / n, 3) if n else None,
            "by_class": dict(Counter(r["sighting"] for r in rows)),
            "wrong": [r for r in rows if not r["right"]],
            "photos_with_a_right_sighting": len(seen_right), "photos": len(samples)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="accurate")
    ap.add_argument("--videos", default=str(ROOT / "work" / "sample-videos"))
    ap.add_argument("--scene", default=str(ROOT / "work" / "scene"))
    ap.add_argument("--warmup", type=float, default=15.0, help="seconds both systems run before recording")
    ap.add_argument("--plan", default="safety:15,wildlife:30,safety:10", help="system:seconds, in order")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--showcase-fps", type=float, default=3.0, help="analysis rate of each wildlife feed")
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "toggle"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="p2e_toggle_"))
    vids, replays = Path(a.videos), sorted(Path(a.scene).glob("site_replay_*.mp4"))
    cams = [{"id": "gate-01", "name": "Gate · worker zone", "source": str(DEMO_VIDEO)},
            {"id": "hall-02", "name": "Entry hall", "source": str(vids / "people-detection.mp4")},
            {"id": "corridor-03", "name": "Corridor", "source": str(vids / "one-by-one-person-detection.mp4")},
            {"id": "test-04", "name": "Test photos · labelled", "source": str(replays[0]) if replays else ""}]
    for c in cams:
        if not Path(c["source"]).is_file():
            sys.exit(f"missing {c['source']}: see scripts/record_wall.py for the sources")
    site = work / "site.yaml"
    site.write_text(json.dumps({"spec": "builtin", "model": a.model, "shadow": True,
                                "alerts_dir": str(work / "alerts"), "cameras": cams}))
    safety = Engine(SiteConfig.load(site)).start()
    got = showcase.start(analysis_fps=a.showcase_fps)
    if got is None:
        safety.stop()
        sys.exit("bundled showcase missing")
    wild, card = got
    service.detach_all()
    service.attach(safety)
    key = service.attach_showcase(wild, card)
    plan = [(s.split(":")[0], float(s.split(":")[1])) for s in a.plan.split(",")]
    raw = work / "toggle_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    stills: dict[str, np.ndarray] = {}
    try:
        time.sleep(a.warmup)
        period, n, t0 = 1.0 / a.fps, 0, time.monotonic()
        for system, secs in plan:
            seg0 = time.monotonic()
            while time.monotonic() - seg0 < secs:
                frame = cv2.imdecode(np.frombuffer(service.wall_image(system if system != "wildlife" else key), np.uint8),
                                     cv2.IMREAD_COLOR)
                vw.write(frame)
                n += 1
                if time.monotonic() - seg0 >= secs * 0.6 and system not in stills:
                    stills[system] = frame
                time.sleep(max(0.0, t0 + n * period - time.monotonic()))
        for cam in wild.cameras.values():
            if cam.live_jpeg:
                (out / f"wildlife_{cam.cfg.id}.jpg").write_bytes(cam.live_jpeg)
    finally:
        vw.release()
        s_status, w_status = safety.status(), wild.status()
        service.detach_all()
        safety.stop()
        wild.stop()
    for system, frame in stills.items():
        cv2.imwrite(str(out / f"toggle_{system}.png"), frame)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "24", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "toggle.mp4")], check=True)
    alerts_dir = Path(wild.cfg.alerts_dir)
    summary = {"plan": plan, "warmup_s": a.warmup, "wall_frames": n,
               "safety": {"model": s_status["model"], "inference_ms_p50": s_status["inference_ms_p50"],
                          "alerts": sum(c["alerts"] for c in s_status["cameras"]),
                          "fps_per_camera": [c["served_fps_10s"] for c in s_status["cameras"]],
                          "latency_ms_p95": [c["latency_ms_p95"] for c in s_status["cameras"]]},
               "wildlife": {"model": w_status["model"], "inference_ms_p50": w_status["inference_ms_p50"],
                            "fps_per_camera": [c["served_fps_10s"] for c in w_status["cameras"]],
                            "latency_ms_p95": [c["latency_ms_p95"] for c in w_status["cameras"]],
                            "uptime_s": w_status["uptime_s"], **check_sightings(wild, alerts_dir)},
               "note": "Both systems ran at once on one 4-core CPU. Wildlife feeds replay 32 held-out test photos "
                       "(3 s each); each sighting was checked against the photo's human label."}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "toggle_recording.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(alerts_dir.parent, ignore_errors=True)
    print(json.dumps({k: v for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
