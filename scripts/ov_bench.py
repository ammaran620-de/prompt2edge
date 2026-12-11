"""Network-only latency of the exported OpenVINO models (FP32 vs INT8), batch 1, on CPU.

The end-to-end numbers in results/export.json include resizing and box post-processing;
this isolates the network so the INT8 effect is visible on its own."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[1]


def bench(folder: Path, runs: int, threads: int | None, precision: str | None = None) -> dict:
    core = ov.Core()
    xml = next(folder.glob("*.xml"))
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if precision:
        cfg["INFERENCE_PRECISION_HINT"] = precision
    if threads:
        cfg["INFERENCE_NUM_THREADS"] = threads
    cm = core.compile_model(core.read_model(xml), "CPU", cfg)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    req = cm.create_infer_request()
    for _ in range(10):
        req.infer({0: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        req.infer({0: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"model": folder.name, "precision": str(cm.get_property("INFERENCE_PRECISION_HINT")).split("'")[1], "median_ms": round(statistics.median(ts), 2),
            "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2), "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fp32", default=str(ROOT / "work" / "train" / "edge_human" / "weights" / "best_openvino_model"))
    ap.add_argument("--int8", default=str(ROOT / "p2e" / "assets" / "model"), help="default: the shipped model")
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    # On CPUs with AMX, OpenVINO runs an FP32 model in bfloat16 by default; also time true FP32.
    res = [bench(Path(a.fp32), a.runs, None, "f32"), bench(Path(a.fp32), a.runs, None), bench(Path(a.int8), a.runs, None)]
    out = {"note": "network only, batch 1, 640x640, OpenVINO CPU plugin, LATENCY hint", "results": res,
           "openvino": ov.__version__}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ov_bench.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
