"""Render the project-page demo with the same logic the live engine uses.

1. Video: the bundled sample clip (workers in hard hats and vests) run through the full
   alert path at 5 analysed fps: per-class thresholds, tracking, debounced rules
   (5 of 8 frames), crop verifier. People are drawn green while compliant and red only
   when an alert is actually raised. Writes docs/assets/demo.mp4, a short demo.gif and
   results/demo_clip.json (frames analysed, alerts raised).
2. Stills: held-out Construction-PPE test images where the pipeline raises an alert,
   drawn the same way, for the alert gallery (docs/assets/alert_*.jpg). Each still is
   checked against the human labels so the caption can say whether the alert was right.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2e.assets import DEMO_VIDEO, MODEL, SPEC  # noqa: E402
from p2e.config import load_spec  # noqa: E402
from p2e.runtime.detector import Detector, filter_by_class  # noqa: E402
from p2e.runtime.overlay import banner  # noqa: E402
from p2e.runtime.overlay import draw as _draw  # noqa: E402
from p2e.runtime.rules import RuleEngine, has_item  # noqa: E402
from p2e.runtime.tracker import IouTracker, Track  # noqa: E402
from p2e.runtime.verifier import CropVerifier  # noqa: E402

def draw(img, spec, tracks, alerting):
    return _draw(img, spec.class_names, tracks, alerting)


def run_video(det, spec, thr, video: Path, out_dir: Path, fps: float = 5.0) -> dict:
    tracker, rules, verifier = IouTracker(), RuleEngine(spec), CropVerifier(det, spec)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 15
    step = max(1, int(round(src_fps / fps)))
    tmp = Path(tempfile.mkdtemp())
    alert_until: dict[int, tuple[str, float]] = {}
    i = n = alerts = candidates = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step:
            continue
        now = n / fps
        d = filter_by_class(det([frame])[0], thr)
        tracks = tracker.update(d.boxes, d.scores, d.classes)
        h, w = frame.shape[:2]
        for cand in rules.update(tracks, (w, h), now=now):
            candidates += 1
            if verifier.confirm(frame, cand.rule, cand.track, tracks):
                alerts += 1
                alert_until[cand.track.track_id] = (cand.rule.name, now + 2.0)
        active = {k: v[0] for k, v in alert_until.items() if v[1] >= now}
        draw(frame, spec, tracks, active)
        banner(frame, f"Prompt2Edge  |  live rules: hard hat, vest, forklift  |  alerts so far: {alerts}")
        cv2.imwrite(str(tmp / f"f{n:05d}.jpg"), frame)
        n += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "f%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart",
                    str(out_dir / "demo.mp4")], check=True)
    gif_frames = int(9 * fps)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-start_number", str(int(4 * fps)),
                    "-i", str(tmp / "f%05d.jpg"), "-frames:v", str(gif_frames), "-vf",
                    "scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse",
                    str(out_dir / "demo.gif")], check=True)
    return {"video": video.name, "seconds": round(i / src_fps, 1), "frames_analysed": n, "analysed_fps": fps,
            "rule_candidates": candidates, "alerts": alerts, "verifier_rejected": verifier.rejected,
            "note": "workers in this clip wear hard hats and vests throughout, so every alert here would be false"}


def run_stills(det, spec, thr, test_dir: Path, out_dir: Path, n_out: int = 6) -> list[dict]:
    from rule_eval import GT_NO_HELMET, GT_NO_VEST, GT_PERSON, _gt
    from p2e.metrics import box_iou
    from p2e.runtime.rules import region_box, overlap_fraction
    verifier = CropVerifier(det, spec)
    rules = {r.name: r for r in spec.rules}
    picked = []
    for p in sorted(test_dir.glob("*.jpg")):
        frame = cv2.imread(str(p))
        h, w = frame.shape[:2]
        d = filter_by_class(det([frame])[0], thr)
        tracks = [Track(k, int(c), b, float(s)) for k, (b, s, c) in enumerate(zip(d.boxes, d.scores, d.classes))]
        gt = _gt(p, w, h)
        flagged, correct = {}, True
        for t in tracks:
            if spec.class_names[t.cls] != "person":
                continue
            for name, item, region in (("no_helmet", "helmet", "top"), ("no_vest", "vest", "torso")):
                items = [u.box for u in tracks if u.cls == spec.index(item)]
                ov = float(rules[name].params.get("min_overlap", 0.3))
                if not has_item(t.box, items, region, ov) and verifier.confirm(frame, rules[name], t, tracks):
                    flagged.setdefault(t.track_id, []).append(name)
                    # right if a labelled person here carries the matching "no_*" label
                    gp = gt.get(GT_PERSON, np.zeros((0, 4), np.float32))
                    j = int(np.argmax(box_iou(t.box[None], gp)[0])) if len(gp) else -1
                    bad = gt.get(GT_NO_HELMET if name == "no_helmet" else GT_NO_VEST, [])
                    ok = j >= 0 and any(overlap_fraction(b, region_box(gp[j], region)) >= 0.5 for b in bad)
                    correct &= ok
        if not flagged or len(tracks) > 25 or min(h, w) < 400:
            continue
        img = frame.copy()
        draw(img, spec, tracks, {k: " + ".join(v) for k, v in flagged.items()})
        picked.append({"image": p.name, "alerts": sum(len(v) for v in flagged.values()), "matches_human_labels": correct,
                       "_img": img})
    # Show a fair mix: the gallery caption reports how many shown alerts match the labels.
    right = [x for x in picked if x["matches_human_labels"]]
    wrong = [x for x in picked if not x["matches_human_labels"]]
    chosen = right[: n_out - 1] + wrong[:1]
    for f in out_dir.glob("alert_*.jpg"):
        f.unlink()
    out = []
    for k, x in enumerate(chosen, 1):
        img = x.pop("_img")
        s = 640 / max(img.shape[:2])
        cv2.imwrite(str(out_dir / f"alert_{k}.jpg"), cv2.resize(img, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append({**x, "file": f"alert_{k}.jpg"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--video", default=str(DEMO_VIDEO))
    ap.add_argument("--test-images", required=True, help="Construction-PPE images/val directory (held-out test set)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets"))
    a = ap.parse_args()
    spec = load_spec(a.spec)
    thr = spec.thresholds(0.35)
    det = Detector(a.model, conf=min(thr))
    out = Path(a.out)
    res = {"video": run_video(det, spec, thr, Path(a.video), out), "stills": run_stills(det, spec, thr, Path(a.test_images), out)}
    (ROOT / "results" / "demo_clip.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
