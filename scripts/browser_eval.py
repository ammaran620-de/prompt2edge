"""Score the browser demo's own model files (docs/demo/weights, full-precision ONNX), as the page runs them.

The ONNX files are converted, unchanged, to OpenVINO IR so the Python tools can run them:
  map    detection mAP@50 of one detector file on the 200 test images (the score shown on the page)
  video  hard hat and vest alerts on the three real videos with the two-stage check and vote (scripts/video_vote_eval.py),
         at the page's own per-class thresholds for that model (--conf)
  check  the reference result the page compares a graphics-card run with (docs/demo/media/check.json), decoded by
         the page's own code (docs/demo/core.js, run in Node)

    python scripts/browser_eval.py map --onnx docs/demo/weights/safety_fast.onnx --test <test images> --out results/browser/fast_map.json
    python scripts/browser_eval.py video --onnx docs/demo/weights/safety.onnx --videos <sample-videos> --out results/browser/video_accurate.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def to_ir(onnx_path: Path, meta_from: Path, size: int) -> Path:
    import openvino as ov
    out = Path(tempfile.mkdtemp()) / (onnx_path.stem + "_openvino_model")
    out.mkdir()
    ov.save_model(ov.convert_model(str(onnx_path)), str(out / (onnx_path.stem + ".xml")), compress_to_fp16=False)
    meta = (meta_from / "metadata.yaml").read_text()
    lines = [l for l in meta.splitlines() if not l.startswith("p2e_label")]
    (out / "metadata.yaml").write_text("p2e_label: " + onnx_path.name + " (browser file, full precision)\n" + "\n".join(lines) + "\n")
    return out


def check_ref(det: Path, name: str, out: Path, conf: str) -> int:
    """Run the model on the page's check image (letterboxed as the page does) and store the decoded boxes."""
    import cv2
    import numpy as np
    import openvino as ov
    im = cv2.imread(str(ROOT / "docs/demo/media/check_site.png"))[:, :, ::-1]
    h, w = im.shape[:2]
    size = 640
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    left, top = round((size - nw) / 2 - 0.1), round((size - nh) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else im
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    model = ov.Core().compile_model(next(det.glob("*.xml")), "CPU")
    y = model({0: x})[model.output(0)]
    tmp = Path(tempfile.mkdtemp()) / "out.json"
    tmp.write_text(json.dumps({"data": y.ravel().tolist(), "dims": list(y.shape), "w": w, "h": h}))
    js = ("const P=require(%r);const o=JSON.parse(require('fs').readFileSync(%r));const lb=P.letterbox(o.w,o.h,640);"
          "const d=P.toFrame(P.decode(o.data,o.dims[1]-4,o.dims[2],%s,0.6),lb,o.w,o.h);"
          "console.log(JSON.stringify(d.map(x=>({cls:x.cls,score:+x.score.toFixed(3),box:x.box.map(v=>+v.toFixed(1))}))))") % (
        str(ROOT / "docs/demo/core.js"), str(tmp), json.dumps([float(v) for v in conf.split(",")]))
    got = json.loads(subprocess.check_output(["node", "-e", js], text=True))
    ref = json.loads(out.read_text()) if out.exists() else {}
    ref[name] = got
    out.write_text(json.dumps(ref, separators=(",", ":")))
    print(name, got)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["map", "video", "check"])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--test")
    ap.add_argument("--videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", default="0.6,0.35,0.25,0.35", help="per-class thresholds the page uses for this model")
    a = ap.parse_args(argv)
    from p2e.assets import MODEL, TWOSTAGE
    det = to_ir(Path(a.onnx), MODEL, 640)
    if a.cmd == "check":
        return check_ref(det, Path(a.onnx).stem, Path(a.out), a.conf)
    if a.cmd == "map":
        from p2e.config import load_spec
        from p2e.datasets import CONSTRUCTION_PPE_MAP
        from p2e.evaluate import evaluate, yolo_predictor
        from p2e.frames import list_images
        names = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml").class_names
        r = evaluate(yolo_predictor(str(det)), list_images(a.test), CONSTRUCTION_PPE_MAP, names, Path(a.onnx).name)
        rep = {"what": "Browser file scored on the 200 test images", "file": a.onnx, **r}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps({k: rep[k] for k in ("map50", "map50_95")}), {c: v["ap50"] for c, v in r["per_class"].items()})
        return 0
    web = Path(a.onnx).parent
    hh = to_ir(web / "hardhat_cls.onnx", TWOSTAGE / "helmet", 160)
    vv = to_ir(web / "vest_cls.onnx", TWOSTAGE / "vest", 128)
    return subprocess.call([sys.executable, "-I", str(ROOT / "scripts" / "video_vote_eval.py"), "--videos", a.videos,
                            "--pick", str(ROOT / "results" / "twostage" / "val_pick_h160.json"), "--helmet", str(hh),
                            "--vest", str(vv), "--model", str(det), "--conf", a.conf, "--settings", "one_stage", "two_stage", "--out", a.out])


if __name__ == "__main__":
    sys.exit(main())
