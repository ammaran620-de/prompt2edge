"""A second dashboard for a retrained model: the same engine running a model built by `p2e build`.

The showcase plays the model's held-out test photos as four feeds (3 s per photo) through the normal engine,
and the dashboard shows its live detections next to the numbers from its build card. It is how a viewer sees
the same system adapt to a new dataset. The bundled showcase is the African Wildlife build
(p2e/assets/showcase_wildlife); any registry model with a samples/ folder works (`--showcase site_a@v1`).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from p2e.frames import list_images
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig

BUNDLED = Path(__file__).resolve().parent / "assets" / "showcase_wildlife"


def locate(ref: str | None) -> Path | None:
    if ref in (None, "", "bundled", "wildlife-bundled"):
        return BUNDLED if (BUNDLED / "card.json").exists() else None
    p = Path(ref)
    if (p / "card.json").exists():
        return p
    from p2e.registry import find
    return find(ref)


def _letterbox(img: np.ndarray, w: int = 640, h: int = 360) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    # grey 114 is the padding the detector was trained with; dark bars read as large dark animals
    out = np.full((h, w, 3), 114, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def make_feeds(samples: list[Path], out_dir: Path, feeds: int = 4, hold_s: float = 3.0, fps: int = 10) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(feeds):
        mine = samples[k::feeds] or samples
        p = out_dir / f"feed_{k + 1}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
        for s in mine:
            frame = _letterbox(cv2.imread(str(s)))
            for _ in range(int(hold_s * fps)):
                vw.write(frame)
        vw.release()
        paths.append(p)
    return paths


def start(ref: str | None = None, analysis_fps: float = 3.0) -> tuple[Engine, dict] | None:
    """Start the showcase engine; None when the model or its samples are not there."""
    vdir = locate(ref)
    if vdir is None:
        return None
    card = json.loads((vdir / "card.json").read_text())
    samples = list_images(vdir / "samples") if (vdir / "samples").is_dir() else []
    if not samples:
        return None
    work = Path(tempfile.mkdtemp(prefix="p2e_showcase_"))
    feeds = make_feeds(samples, work / "feeds")
    cams = [CameraConfig(id=f"feed-{i + 1}", source=str(p), name=f"Test photos {i + 1}") for i, p in enumerate(feeds)]
    cfg = SiteConfig(spec=str(vdir / "spec.yaml"), model=str(vdir / "model"), cameras=cams,
                     imgsz=int(card.get("imgsz", 640)), analysis_fps=analysis_fps, motion=False, verify=False,
                     shadow=True, alerts_dir=str(work / "alerts"))
    card = {**card, "ref": card.get("name", "model") + " " + card.get("version", ""),
            "samples_shown": len(samples)}
    return Engine(cfg).start(), card
