"""Train the distilled edge model (Ultralytics YOLO) on a YOLO dataset."""
from __future__ import annotations

import json
import time
from pathlib import Path


def train_student(data_yaml: str | Path, out_dir: str | Path, name: str, weights: str = "yolo26s.pt",
                  epochs: int = 30, imgsz: int = 640, batch: int = 16, seed: int = 0,
                  device: str | None = None, workers: int = 4, patience: int = 15, **extra) -> dict:
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no usage analytics from a client's training run

    device = device or ("0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    started = time.perf_counter()
    model = YOLO(weights)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
                deterministic=True, device=device, workers=workers, patience=patience,
                project=str(out_dir), name=name, exist_ok=True, plots=False, verbose=False, **extra)
    seconds = time.perf_counter() - started
    run = out_dir / name
    best = run / "weights" / "best.pt"
    info = {"name": name, "data": str(data_yaml), "init_weights": weights, "epochs": epochs,
            "imgsz": imgsz, "batch": batch, "seed": seed, "device": device,
            "train_seconds": round(seconds, 1), "best": str(best), "extra": extra}
    (run / "p2e_train.json").write_text(json.dumps(info, indent=2))
    return info
