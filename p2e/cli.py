"""Prompt2Edge command line.

Run it:
  p2e demo                                  # bundled model + sample camera, dashboard on :8080
  p2e init site.yaml                        # write a site config for your own cameras
  p2e serve --site site.yaml [--port 8080]  # run your cameras

Build a new detector (needs: pip install "prompt2edge[train]"):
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

    os.environ["P2E_SITE"] = str(Path(a.site).resolve())
    showcase = getattr(a, "showcase", None)
    if showcase:
        os.environ["P2E_SHOWCASE"] = showcase
    print(f"Prompt2Edge dashboard: http://localhost:{a.port}/   (health: /health, metrics: /metrics)")
    if showcase:
        print("  second system on the toggle: " + ("bundled wildlife model" if showcase == "bundled" else showcase))
    uvicorn.run("p2e.service:app", host=a.host, port=a.port, log_level="warning")


SITE_TEMPLATE = """# Prompt2Edge site config. One site = one detector + its rules + a list of cameras.
spec: builtin             # bundled PPE spec (classes, thresholds, rules); or a path to your own
model: {model}           # builtin = YOLO26s (8 cameras per 4-core CPU, 89.8% mAP@50)
                          # accurate = YOLO26m (4 cameras per 4-core CPU, 92.0% mAP@50); or a path to a model folder
analysis_fps: 5           # analysed frames per second per camera
motion: true              # skip the model on static scenes (with a keep-alive every 2 s)
verify: true              # zoomed second look before any alert
shadow: {shadow}            # true = log alerts for review but send nothing (first weeks on a new site)
alerts_dir: {alerts}
webhook_url: null         # e.g. https://your-vms/hooks/p2e (POSTs one JSON per alert)
timezone: UTC             # clock and alert times on the dashboard, e.g. Asia/Karachi (stored times stay UTC)
cameras:
  - id: {cam_id}
    source: {source}
  # - id: gate-02
  #   source: rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102   # use the camera's sub-stream
  #   rules: [no_helmet, no_vest]                                         # default: all rules
"""


def cmd_init(a) -> None:
    out = Path(a.path)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (use --force to overwrite)")
    from p2e.assets import DEMO_VIDEO
    out.write_text(SITE_TEMPLATE.format(shadow="true ", alerts="runs/alerts", cam_id="demo-01", source=DEMO_VIDEO,
                                        model="accurate" if getattr(a, "accurate", False) else "builtin "))
    print(f"wrote {out}: edit the cameras, then run  p2e serve --site {out}")


def cmd_dataset(a) -> None:
    from p2e.dataset import import_dataset, report_markdown

    r = import_dataset(a.path, a.out if a.action == "import" else None, fmt=a.format, seed=a.seed)
    print(report_markdown(r))
    if a.action == "import":
        print(f"YOLO dataset written: {r['data_yaml']}")


def cmd_build(a) -> None:
    from p2e.pipeline import build

    card = build(a.dataset, a.name, work=a.work, base=a.base, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                 compare=a.compare, rules=a.rules, fmt=a.format, seed=a.seed)
    print(json.dumps({k: card[k] for k in ("name", "version", "test_int8", "speed_ms_per_image")}, indent=1))


def cmd_models(a) -> None:
    from p2e.registry import list_models, root

    rows = list_models()
    if not rows:
        print(f"no models in {root()} yet: run p2e build")
    for r in rows:
        t = r["test"]
        print(f"{r['ref']:<24} {', '.join(r['classes'] or [])[:40]:<42} mAP@50 {t.get('map50', 0):.1%}  "
              f"{r['speed_ms_per_image']} ms  {r['created_utc'][:10]}")


def cmd_export_reviews(a) -> None:
    """Copy reviewed alerts (snapshots + a JSON list) out of an alerts folder, ready to label for the next
    training round. False alarms are the hard negatives the model got wrong on this site."""
    import json
    import shutil
    from pathlib import Path

    from p2e.runtime.store import AlertStore

    src, out = Path(a.alerts), Path(a.out)
    store = AlertStore(src / "alerts.db")
    rows = store.query(limit=1_000_000, review=None if a.review == "all" else a.review)
    rows = [r for r in rows if r["review"] != "open"] if a.review == "all" else rows
    for r in rows:
        d = out / r["review"]
        d.mkdir(parents=True, exist_ok=True)
        snap = src / "snapshots" / r["snapshot"]
        if snap.is_file():
            shutil.copy2(snap, d / r["snapshot"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "reviews.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps({"exported": len(rows), "out": str(out), "stats": store.review_stats()["overall"]}, indent=1))


def cmd_demo(a) -> None:
    from p2e.assets import DEMO_VIDEO
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    site = work / "demo_site.yaml"
    site.write_text(SITE_TEMPLATE.format(shadow="true ", alerts=str((work / "alerts").resolve()),
                                         cam_id="demo-01", source=DEMO_VIDEO,
                                         model="accurate" if getattr(a, "accurate", False) else "builtin "))
    a.site = str(site)
    if a.showcase == "none":
        a.showcase = None
    cmd_serve(a)


def setup_logging() -> None:
    """P2E_LOG_LEVEL (default INFO); P2E_LOG_FORMAT=json gives one JSON object per line for log collectors."""
    import logging

    class JsonFormatter(logging.Formatter):
        def format(self, r: logging.LogRecord) -> str:
            return json.dumps({"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"), "level": r.levelname,
                               "logger": r.name, "msg": r.getMessage()})

    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter() if os.environ.get("P2E_LOG_FORMAT") == "json"
                   else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=os.environ.get("P2E_LOG_LEVEL", "INFO").upper(), handlers=[h], force=True)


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

    s = sub.add_parser("demo", help="run the bundled model on the bundled sample clip")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--workdir", default="p2e-demo")
    s.add_argument("--accurate", action="store_true", help="use the bundled YOLO26m (more accurate, about half the cameras)")
    s.add_argument("--showcase", default="bundled", help="second system on the dashboard toggle: bundled (the wildlife "
                   "model), a registry name such as site_a@v1, or none")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("init", help="write a site config to edit")
    s.add_argument("path", nargs="?", default="site.yaml")
    s.add_argument("--force", action="store_true")
    s.add_argument("--accurate", action="store_true", help="use the bundled YOLO26m (more accurate, about half the cameras)")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("dataset", help="check or import a YOLO, COCO or Pascal VOC dataset")
    s.add_argument("action", choices=["check", "import"])
    s.add_argument("path")
    s.add_argument("--out", default="work/dataset")
    s.add_argument("--format", choices=["yolo", "coco", "voc"], default=None, help="default: detect")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_dataset)

    s = sub.add_parser("build", help="dataset -> checked, trained, tested, exported and registered model")
    s.add_argument("--dataset", required=True)
    s.add_argument("--name", required=True, help="registry name, e.g. site_a")
    s.add_argument("--base", default="yolo26n.pt", help="starting weights (yolo26n/s/m.pt or a .pt of yours)")
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--compare", default=None, help="registry model to compare with, e.g. site_a@v1")
    s.add_argument("--rules", default=None, help="YAML with rules: and thresholds: for the new spec")
    s.add_argument("--format", choices=["yolo", "coco", "voc"], default=None)
    s.add_argument("--work", default="work/builds")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_build)

    s = sub.add_parser("models", help="list models in the registry (./models or P2E_REGISTRY)")
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("export-reviews", help="copy reviewed alerts out for the next training round")
    s.add_argument("--alerts", default="runs/alerts", help="alerts folder of a site (alerts_dir)")
    s.add_argument("--out", default="runs/reviews")
    s.add_argument("--review", default="false_alarm", choices=["false_alarm", "confirmed", "all"])
    s.set_defaults(fn=cmd_export_reviews)

    s = sub.add_parser("serve", help="run the engine and dashboard for a site config")
    s.add_argument("--site", required=True)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--showcase", default=None, help="also run a model built by p2e build next to the site, on the "
                   "dashboard toggle: bundled (the wildlife model) or a registry name such as site_a@v1")
    s.set_defaults(fn=cmd_serve)

    a = ap.parse_args()
    setup_logging()
    if getattr(a, "int8", False) and a.cmd == "export" and not a.data:
        ap.error("--data is required for INT8 calibration (or pass --fp32)")
    a.fn(a)


if __name__ == "__main__":
    main()
