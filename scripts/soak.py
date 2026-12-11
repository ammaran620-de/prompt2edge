"""Soak and reconnect test.

Runs the full engine for a long period with several file cameras plus one
network camera (an MPEG-TS over HTTP stream served by a local ffmpeg). Midway,
the network stream is killed and restarted, as when a camera or NVR reboots.
Pass = the camera reconnects on its own and frames resume, and memory stays flat.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p2e.runtime.engine import CameraConfig, Engine, SiteConfig  # noqa: E402

PORT = 18090


def serve(video: Path) -> subprocess.Popen:
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-re", "-stream_loop", "-1", "-i", str(video),
                             "-c", "copy", "-f", "mpegts", "-listen", "1", f"http://127.0.0.1:{PORT}/cam"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(model: str, videos: list[Path], file_cams: int, minutes: float, out_dir: Path) -> dict:
    srv = serve(videos[0])
    time.sleep(1.0)
    cams = [CameraConfig(id=f"file{i:02d}", source=str(videos[i % len(videos)])) for i in range(file_cams)]
    cams.append(CameraConfig(id="net00", source=f"http://127.0.0.1:{PORT}/cam"))
    shutil.rmtree(out_dir, ignore_errors=True)
    cfg = SiteConfig(spec=str(ROOT / "p2e" / "assets" / "ppe.yaml"), model=model, cameras=cams,
                     analysis_fps=5, motion=True, verify=True, alerts_dir=str(out_dir))
    eng = Engine(cfg).start()
    proc = psutil.Process()
    rss, t0 = [], time.monotonic()
    killed_at = restarted_at = None
    frames_before = frames_after = None
    end = t0 + minutes * 60
    while time.monotonic() < end:
        time.sleep(15)
        el = time.monotonic() - t0
        rss.append([round(el), round(proc.memory_info().rss / 1e6, 1)])
        net = eng.cameras["net00"].stream.stats
        if killed_at is None and el >= minutes * 60 * 0.4:
            frames_before = net.frames_read
            srv.kill()
            srv.wait()
            killed_at = el
        elif killed_at is not None and restarted_at is None and el - killed_at >= 20:
            srv = serve(videos[0])
            restarted_at = el
        elif restarted_at is not None and frames_after is None and el - restarted_at >= 45:
            frames_after = net.frames_read
    st = eng.status()
    net = eng.cameras["net00"].stream.stats
    eng.stop()
    srv.kill()
    ok = frames_after is not None and frames_after > (frames_before or 0) and net.connected
    warm = [m for t, m in rss if t >= 120] or [m for _, m in rss]
    return {"cameras": len(cams), "minutes": minutes, "rss_mb_start": warm[0], "rss_mb_end": warm[-1],
            "rss_mb_max": max(m for _, m in rss), "rss_series": rss,
            "alerts": sum(c["alerts"] for c in st["cameras"]),
            "network_camera": {"killed_at_s": killed_at, "restarted_at_s": restarted_at,
                               "frames_before_kill": frames_before, "frames_45s_after_restart": frames_after,
                               "reconnects": net.reconnects, "connected_at_end": net.connected},
            "network_reconnect": "pass" if ok else "FAIL",
            "status_at_end": st, "definition": __doc__.strip()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "p2e" / "assets" / "model"))
    ap.add_argument("--videos", default=str(ROOT / "data" / "substreams"))
    ap.add_argument("--file-cams", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=20)
    a = ap.parse_args()
    res = run(a.model, sorted(Path(a.videos).glob("*.mp4")), a.file_cams, a.minutes, ROOT / "work" / "soak_alerts")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "soak.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rss_series", "status_at_end")}, indent=2))
