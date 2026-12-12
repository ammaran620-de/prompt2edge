"""Build the 'site photo replay' camera clips used by the video-wall recording.

Each clip shows held-out Construction-PPE test photos (never used for training or tuning), one photo held
for a few seconds, letterboxed to a 640x360 sub-stream. Photos are picked from the human labels only (people
present, a mix of labelled violators and compliant workers), never from what the model predicts.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rule_eval import GT_NO_HELMET, GT_NO_VEST, GT_PERSON, _gt  # noqa: E402


def letterbox(img: np.ndarray, w: int = 640, h: int = 360) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 24, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--per-clip", type=int, default=18)
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    viol, ok = [], []
    for p in sorted(Path(a.test_dir).glob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        if min(h, w) < 400:
            continue
        gt = _gt(p, w, h)
        n = len(gt.get(GT_PERSON, []))
        if not 1 <= n <= 8:
            continue
        (viol if len(gt.get(GT_NO_HELMET, [])) + len(gt.get(GT_NO_VEST, [])) else ok).append(p)
    rnd = random.Random(a.seed)
    rnd.shuffle(viol)
    rnd.shuffle(ok)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fps, hold = 15, int(a.hold_s * 15)
    nv = round(a.per_clip * 0.6)
    for k in range(a.clips):
        pics = viol[k * nv:(k + 1) * nv] + ok[k * (a.per_clip - nv):(k + 1) * (a.per_clip - nv)]
        rnd.shuffle(pics)
        vw = cv2.VideoWriter(str(out / f"site_replay_{k + 1}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
        for p in pics:
            frame = letterbox(cv2.imread(str(p)))
            for _ in range(hold):
                vw.write(frame)
        vw.release()
        (out / f"site_replay_{k + 1}.txt").write_text("\n".join(p.name for p in pics) + "\n")
        print(f"site_replay_{k + 1}.mp4: {len(pics)} photos")
    print(f"pool: {len(viol)} photos with labelled violators, {len(ok)} without")


if __name__ == "__main__":
    main()
