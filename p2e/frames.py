"""Collect training frames from image folders or CCTV videos."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT)


def list_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)


def _thumb(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def sample_video(path: Path, every_s: float = 1.0, max_frames: int = 60,
                 min_change: float = 4.0) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) roughly every `every_s` seconds.

    Near-identical consecutive samples (mean absolute thumbnail change below
    `min_change` grey levels) are skipped: a static CCTV view adds no new
    information to the training set.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_s)))
    last, kept, idx = None, 0, 0
    try:
        while kept < max_frames:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = _thumb(frame)
                if last is None or float(np.abs(t - last).mean()) >= min_change:
                    last = t
                    kept += 1
                    yield idx, frame
            idx += 1
    finally:
        cap.release()


def extract_video_frames(videos: list[Path], out_dir: str | Path, every_s: float = 1.0,
                         max_per_video: int = 60) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for v in videos:
        for idx, frame in sample_video(v, every_s=every_s, max_frames=max_per_video):
            p = out_dir / f"{v.stem}_f{idx:06d}.jpg"
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            written.append(p)
    return written
