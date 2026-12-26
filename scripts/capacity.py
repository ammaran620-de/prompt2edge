"""How many cameras one CPU box can analyse in real time.

Each simulated camera plays a public CCTV-style clip (640x360 at 15 fps, the
usual analytics sub-stream) paced to real time and looped. The engine must serve
every camera at the target rate (5 frames per second) with p95 latency under
1 second. We raise the camera count until that fails, with the motion gate off
and on. Decoding, tracking, rules, verifier and alert writing all run inside
the measured process, so the number is end-to-end, not model-only.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import psutil

from p2e.runtime.detector import Detector
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig

TARGET_FPS = 5.0
LEVELS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32]


def _run(model: str, spec: Path, videos: list[Path], n: int, motion: bool, seconds: float,
         alerts_dir: Path, detector: Detector, alert_clips: bool = True) -> dict:
    cams = [CameraConfig(id=f"cam{i:02d}", source=str(videos[i % len(videos)])) for i in range(n)]
    cfg = SiteConfig(spec=str(spec), model=model, cameras=cams, analysis_fps=TARGET_FPS, motion=motion,
                     verify=True, alerts_dir=str(alerts_dir), alert_clips=alert_clips)
    eng = Engine(cfg, detector=detector).start()
    proc = psutil.Process()
    time.sleep(min(10.0, seconds / 3))  # warm-up: caches, first reconnects
    proc.cpu_percent(None)
    time.sleep(seconds)
    cpu = proc.cpu_percent(None)
    st = eng.status()
    eng.stop()
    cams_st = st["cameras"]
    served = [c["served_fps_10s"] for c in cams_st]
    analysed = sum(c["analysed"] for c in cams_st)
    skipped = sum(c["skipped_motion"] for c in cams_st)
    p95 = max(c["latency_ms_p95"] for c in cams_st)
    ok = min(served) >= 0.9 * TARGET_FPS and p95 < 1000
    return {"cameras": n, "motion_gate": motion, "pass": ok, "min_served_fps": min(served),
            "mean_served_fps": round(sum(served) / n, 2), "p95_latency_ms_worst_camera": p95,
            "inference_share": round(analysed / max(analysed + skipped, 1), 3),
            "process_cpu_percent": round(cpu, 1), "inference_ms_p50": st["inference_ms_p50"],
            "verifier_checked": st["verifier_checked"], "verifier_rejected": st["verifier_rejected"]}


def run_capacity(work: Path, substreams: Path, spec: Path, seconds: float = 60.0, model: str | None = None) -> dict:
    from p2e.assets import MODEL
    from p2e.config import load_spec
    model = model or str(MODEL)  # the shipped model, run by the shipped (OpenVINO-only) runtime
    videos = sorted(substreams.glob("*.mp4"))
    detector = Detector(model, imgsz=640, conf=min(load_spec(spec).thresholds(0.35)))
    alerts_dir = work / "capacity_alerts"
    out = {"target_fps_per_camera": TARGET_FPS, "seconds_per_level": seconds, "model": Path(model).name,
           "clips": [v.name for v in videos], "levels": [], "definition": __doc__.strip()}
    for motion in (False, True):
        best = 0
        for n in LEVELS:
            shutil.rmtree(alerts_dir, ignore_errors=True)
            r = _run(model, spec, videos, n, motion, seconds, alerts_dir, detector)
            out["levels"].append(r)
            print(r, flush=True)
            if not r["pass"]:
                break
            best = n
        out[f"max_cameras_motion_{'on' if motion else 'off'}"] = best
    return out
