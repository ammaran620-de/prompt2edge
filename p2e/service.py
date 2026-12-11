"""HTTP service around the engine: health, Prometheus metrics, status, alerts, snapshots.

Run:  uvicorn p2e.service:app --host 0.0.0.0 --port 8080   (P2E_SITE=configs/site.yaml)
"""
from __future__ import annotations

import html
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from p2e.runtime.engine import Engine, SiteConfig

STALE_AFTER_S = 10.0
_engine: Engine | None = None


def get_engine() -> Engine:
    if _engine is None:
        raise HTTPException(503, "engine not started")
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    site = os.environ.get("P2E_SITE")
    if site:
        _engine = Engine(SiteConfig.load(site)).start()
    yield
    if _engine:
        _engine.stop()


app = FastAPI(title="Prompt2Edge", version="1.0.0", lifespan=lifespan)


def attach(engine: Engine) -> None:
    """Use an already-running engine (tests, benchmarks)."""
    global _engine
    _engine = engine


@app.get("/health")
def health():
    """200 when every camera delivered a frame recently; 503 otherwise (for load balancers / Docker)."""
    import time

    eng = get_engine()
    now = time.monotonic()
    stale = [c.cfg.id for c in eng.cameras.values()
             if not c.stream.stats.connected or now - c.stream.stats.last_frame_at > STALE_AFTER_S]
    if stale:
        raise HTTPException(503, {"status": "degraded", "stale_cameras": stale})
    return {"status": "ok", "cameras": len(eng.cameras)}


@app.get("/status")
def status():
    return get_engine().status()


@app.get("/alerts")
def alerts(limit: int = Query(50, ge=1, le=200)):
    return list(reversed(get_engine().sink.recent[-limit:]))


@app.get("/snapshots/{name}")
def snapshot(name: str):
    eng = get_engine()
    base = (eng.sink.out_dir / "snapshots").resolve()
    path = (base / name).resolve()
    if path.parent != base or not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text format, written by hand to keep one source of truth (status())."""
    s = get_engine().status()
    lines = ["# TYPE p2e_inference_ms_p50 gauge", f"p2e_inference_ms_p50 {s['inference_ms_p50']}",
             "# TYPE p2e_batches_total counter", f"p2e_batches_total {s['batches']}"]
    for key, kind in [("analysed", "counter"), ("skipped_motion", "counter"), ("alerts", "counter"),
                      ("reconnects", "counter"), ("analysed_fps_10s", "gauge"), ("latency_ms_p95", "gauge")]:
        lines.append(f"# TYPE p2e_camera_{key} {kind}")
        for c in s["cameras"]:
            lines.append(f'p2e_camera_{key}{{camera="{c["id"]}"}} {c[key]}')
    lines.append("# TYPE p2e_camera_up gauge")
    for c in s["cameras"]:
        lines.append(f'p2e_camera_up{{camera="{c["id"]}"}} {int(c["connected"])}')
    return "\n".join(lines) + "\n"


@app.get("/", response_class=HTMLResponse)
def dashboard():
    s = get_engine().status()
    rows = "".join(
        f"<tr><td>{html.escape(c['id'])}</td><td>{'up' if c['connected'] else 'DOWN'}</td>"
        f"<td>{c['analysed_fps_10s']}</td><td>{c['skipped_motion']}</td><td>{c['alerts']}</td>"
        f"<td>{c['latency_ms_p95']}</td></tr>" for c in s["cameras"])
    cards = "".join(
        f"<figure><img src='/snapshots/{html.escape(a['snapshot'])}' width='320'><figcaption>"
        f"{html.escape(a['camera_id'])} · {html.escape(a['rule'])} · {html.escape(a['at_utc'])}</figcaption></figure>"
        for a in list(reversed(get_engine().sink.recent))[:12])
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=5>
<title>Prompt2Edge</title><style>body{{font:14px system-ui;margin:24px}}td,th{{padding:4px 10px}}
figure{{display:inline-block;margin:6px}}</style>
<h1>Prompt2Edge</h1><p>model {html.escape(s['model'])} · uptime {s['uptime_s']} s ·
inference p50 {s['inference_ms_p50']} ms · verifier rejected {s['verifier_rejected']} of {s['verifier_checked']}</p>
<table><tr><th>camera</th><th>state</th><th>analysed fps</th><th>skipped (no motion)</th><th>alerts</th>
<th>p95 latency ms</th></tr>{rows}</table><h2>Recent alerts</h2>{cards}"""
