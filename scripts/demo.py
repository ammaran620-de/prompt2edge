"""Render a short annotated demo clip (GIF for the project page) from a public sample video.

Boxes are drawn exactly as the engine sees them: edge-model detections, track ids,
and red labels for people a rule currently flags. This is a visual demo only;
the measured numbers live in results/*.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector  # noqa: E402
from p2e.runtime.rules import violates  # noqa: E402
from p2e.runtime.tracker import IouTracker  # noqa: E402

COLORS = {"person": (255, 180, 0), "helmet": (0, 220, 255), "vest": (0, 200, 0), "forklift": (200, 0, 200)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start-s", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "demo.gif"))
    a = ap.parse_args()
    spec = load_spec(ROOT / "configs" / "construction_ppe.yaml")
    det = Detector(a.model, imgsz=640, conf=0.35)
    tracker = IouTracker()
    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start_s * src_fps))
    step = max(1, int(round(src_fps / a.fps)))
    tmp = Path(tempfile.mkdtemp())
    n = 0
    for i in range(int(a.seconds * src_fps)):
        ok, frame = cap.read()
        if not ok:
            break
        if i % step:
            continue
        d = det([frame])[0]
        tracks = tracker.update(d.boxes, d.scores, d.classes)
        h, w = frame.shape[:2]
        for t in tracks:
            name = spec.class_names[t.cls]
            x1, y1, x2, y2 = map(int, t.box)
            flags = [r.name for r in spec.rules if name == r.params.get("subject")
                     and violates(r, spec, t, tracks, (w, h))]
            color = (0, 0, 255) if flags else COLORS.get(name, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{name} #{t.track_id}" + (f"  {', '.join(flags)}" if flags else "")
            cv2.putText(frame, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(tmp / f"f{n:04d}.jpg"), frame)
        n += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i", str(tmp / "f%04d.jpg"),
                    "-vf", "scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse",
                    a.out], check=True)
    print(f"wrote {a.out} ({n} frames)")


if __name__ == "__main__":
    main()
