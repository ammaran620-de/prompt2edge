"""Rebuild trainable PyTorch weights of the shipped default model from its full-precision ONNX copy.

The PyTorch file of the 89.8% model (YOLO26s, trained 12 Dec 2026) is not kept in the repo. Its full-precision ONNX
copy is (docs/demo/weights/safety_fast.onnx), with every layer named. That copy has each batch norm folded into the
convolution before it, so the rebuild puts the folded weights in the convolution and sets each batch norm to pass
values through with the folded bias. The one-to-one head, which ONNX export leaves out, starts as a copy of the
exported head. A check folds the rebuilt model again and compares it with the ONNX weights.

    python scripts/rebuild_weights.py --onnx docs/demo/weights/safety_fast.onnx --out work/rebuilt/default_rebuilt.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="yolo26s.yaml")
    a = ap.parse_args(argv)
    from ultralytics.nn.tasks import DetectionModel
    m = onnx.load(a.onnx)
    W = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in m.graph.initializer if i.name.startswith("model.")}
    meta = {p.key: p.value for p in m.metadata_props}
    names = eval(meta["names"], {})  # a plain dict literal written by the exporter
    model = DetectionModel(a.cfg, nc=len(names), verbose=False)
    sd = model.state_dict()
    new, folded, direct = {}, 0, 0
    for k, v in W.items():
        if k.endswith("conv.weight") and k[:-len("conv.weight")] + "bn.weight" in sd:
            base = k[:-len("conv.weight")]
            bn_eps = dict(model.named_modules())[base + "bn"].eps
            new[base + "conv.weight"] = v
            new[base + "bn.weight"] = torch.ones_like(W[base + "conv.bias"])
            new[base + "bn.bias"] = W[base + "conv.bias"]
            new[base + "bn.running_mean"] = torch.zeros_like(W[base + "conv.bias"])
            new[base + "bn.running_var"] = torch.full_like(W[base + "conv.bias"], 1 - bn_eps)
            folded += 1
        elif k.endswith("conv.bias") and k[:-len("conv.bias")] + "bn.weight" in sd:
            continue
        else:
            new[k] = v
            direct += 1
    for k in list(new):  # the one-to-one head starts as a copy of the exported head
        if k.startswith("model.23.cv2.") or k.startswith("model.23.cv3."):
            o = k.replace("model.23.cv", "model.23.one2one_cv", 1)
            if o in sd:
                new[o] = new[k].clone()
    missing = [k for k in sd if k not in new and not k.endswith("num_batches_tracked")]
    model.load_state_dict({**sd, **new}, strict=True)
    model.names = names
    model.args = {"imgsz": 640, "task": "detect"}
    # check: fold again and compare with the ONNX weights
    check = copy.deepcopy(model).eval().fuse(verbose=False).state_dict()
    diff = max(float((check[k] - W[k]).abs().max()) for k in W)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.float(), "epoch": -1, "date": meta.get("date"), "version": meta.get("version"),
                "train_args": {"imgsz": 640, "data": "rebuilt"}}, out)
    rep = {"onnx": a.onnx, "layers_from_onnx": len(W), "batch_norm_unfolded": folded, "copied_as_is": direct,
           "left_at_start_values": missing[:20], "left_count": len(missing), "max_abs_difference_after_refold": diff,
           "names": names, "out": str(out)}
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
