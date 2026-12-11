"""Command line for building a detector for a new client.

  python -m p2e.cli autolabel --spec configs/my.yaml (--images DIR | --videos DIR) --out work/my_ds
  python -m p2e.cli train     --data work/my_ds/data.yaml --name my_det [--epochs 30]
  python -m p2e.cli export    --weights work/train/my_det/weights/best.pt --data work/my_ds/data.yaml
  python -m p2e.cli serve     --site configs/site.yaml [--port 8080]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def cmd_autolabel(a) -> None:
    from p2e.autolabel import autolabel
    from p2e.config import load_spec
    from p2e.frames import extract_video_frames, list_images, list_videos
    from p2e.teachers import build_teacher

    spec = load_spec(a.spec)
    if a.videos:
        frames_dir = Path(a.frames_dir or tempfile.mkdtemp(prefix="p2e_frames_"))
        images = extract_video_frames(list_videos(a.videos), frames_dir, every_s=a.every_s, max_per_video=a.max_per_video)
    else:
        images = list_images(a.images)
    if not images:
        raise SystemExit("no images found")
    stats = autolabel(images, spec, build_teacher(spec, a.teacher), a.out, val_fraction=a.val_fraction)
    print(json.dumps(stats, indent=2))


def cmd_train(a) -> None:
    from p2e.train import train_student

    print(json.dumps(train_student(a.data, a.project, a.name, weights=a.weights, epochs=a.epochs,
                                   imgsz=a.imgsz, batch=a.batch), indent=2))


def cmd_export(a) -> None:
    from ultralytics import YOLO

    kw = {"format": a.format, "imgsz": a.imgsz}
    if a.int8:
        kw.update(int8=True, data=a.data)
    print(YOLO(a.weights).export(**kw))


def cmd_serve(a) -> None:
    import uvicorn

    os.environ["P2E_SITE"] = a.site
    uvicorn.run("p2e.service:app", host=a.host, port=a.port, log_level="info")


def main() -> None:
    ap = argparse.ArgumentParser(prog="p2e", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("autolabel")
    s.add_argument("--spec", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--images")
    g.add_argument("--videos")
    s.add_argument("--out", required=True)
    s.add_argument("--teacher", default=None, help="override the spec's teacher")
    s.add_argument("--frames-dir", default=None)
    s.add_argument("--every-s", type=float, default=1.0)
    s.add_argument("--max-per-video", type=int, default=60)
    s.add_argument("--val-fraction", type=float, default=0.1)
    s.set_defaults(fn=cmd_autolabel)

    s = sub.add_parser("train")
    s.add_argument("--data", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--project", default="work/train")
    s.add_argument("--weights", default="yolo26s.pt")
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16)
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("export")
    s.add_argument("--weights", required=True)
    s.add_argument("--format", default="openvino", choices=["openvino", "onnx"])
    s.add_argument("--int8", action="store_true", default=True)
    s.add_argument("--fp32", dest="int8", action="store_false")
    s.add_argument("--data", help="calibration dataset yaml (needed for INT8)")
    s.add_argument("--imgsz", type=int, default=640)
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("serve")
    s.add_argument("--site", required=True)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(fn=cmd_serve)

    a = ap.parse_args()
    if getattr(a, "int8", False) and a.cmd == "export" and not a.data:
        ap.error("--data is required for INT8 calibration (or pass --fp32)")
    a.fn(a)


if __name__ == "__main__":
    main()
