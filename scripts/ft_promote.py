"""Ship the fine-tuned default model once scripts/ft_compare.py says the keep rule is met.

Copies the INT8 model into p2e/assets/model and records its test-set numbers in results/export.json under the
shipped model's key ("edge_human openvino_int8"); the previous entry is kept as "edge_human openvino_int8 before
maryland" so both stay on record. Refuses to run when the comparison says not to replace.

    python scripts/ft_promote.py --compare results/finetune/test_compare.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = "edge_human openvino_int8"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", required=True)
    a = ap.parse_args(argv)
    cmp = json.loads(Path(a.compare).read_text())
    if not cmp.get("replace_by_rule"):
        print("the keep rule is not met; nothing changed")
        return 1
    src = Path(cmp["new_model"])
    dst = ROOT / "p2e" / "assets" / "model"
    xml = next(src.glob("*.xml"))
    shutil.copyfile(xml, dst / "best.xml")
    shutil.copyfile(xml.with_suffix(".bin"), dst / "best.bin")
    meta = (src / "metadata.yaml").read_text()
    meta = meta.replace("description: Ultralytics YOLO26s model", "p2e_label: YOLO26s INT8 (OpenVINO)\ndescription: Ultralytics YOLO26s model", 1) \
        if "p2e_label" not in meta else meta
    (dst / "metadata.yaml").write_text(meta)
    ex_path = ROOT / "results" / "export.json"
    ex = json.loads(ex_path.read_text())
    old = next(r for r in ex["results"] if r["model"] == KEY)
    old["model"] = KEY + " before maryland"
    new = {"map50": cmp["map50"]["after"], "map50_95": cmp["map50_95"]["after"],
           "per_class": {c: {"gt": v["labelled"], "ap50": v["after"]} for c, v in cmp["ap50"].items()},
           "model": KEY, "images": cmp["test_images"], "ms_per_image": cmp["cpu_ms_per_image_int8"]["new"],
           "size_mb": round((dst / "best.bin").stat().st_size / 1e6, 2), "path": "p2e/assets/model",
           "source": a.compare, "note": "fine-tuned with the University of Maryland forklift yard frames (CC BY 4.0)"}
    ex["results"].append(new)
    ex_path.write_text(json.dumps(ex, indent=2) + "\n")
    print(json.dumps({"shipped": str(dst), "map50": new["map50"], "size_mb": new["size_mb"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
