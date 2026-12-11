"""HTTP service around the engine: health, Prometheus metrics, status, alerts, snapshots.

Run:  uvicorn p2e.service:app --host 0.0.0.0 --port 8080   (P2E_SITE=configs/site.yaml)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response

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


@app.get("/cameras/{cam_id}/live.jpg")
def live(cam_id: str):
    """Latest analysed frame of a camera, annotated (people green when compliant, red while alerting)."""
    cam = get_engine().cameras.get(cam_id)
    if cam is None or cam.live_jpeg is None:
        raise HTTPException(404, "no frame yet")
    return Response(cam.live_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


DASHBOARD = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Prompt2Edge</title>
<style>
body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0f1115;color:#e7e9ee}
header{display:flex;align-items:center;gap:16px;padding:14px 22px;background:#161a21;border-bottom:1px solid #232833}
h1{font-size:18px;margin:0}.pill{padding:3px 10px;border-radius:99px;font-size:12px;background:#232833;color:#aab}
.pill.shadow{background:#3b3214;color:#f2c94c}.pill.ok{background:#12301f;color:#6fe3a1}.pill.bad{background:#3a1717;color:#ff8a8a}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:18px;padding:18px 22px}
.cams{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px}
.cam{background:#161a21;border:1px solid #232833;border-radius:10px;overflow:hidden}
.cam img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#000}
.cam .meta{display:flex;justify-content:space-between;padding:8px 12px;color:#aab;font-size:13px}
.cam b{color:#e7e9ee}aside{background:#161a21;border:1px solid #232833;border-radius:10px;padding:12px}
aside h2{font-size:14px;margin:2px 0 10px}.al{display:flex;gap:10px;margin-bottom:10px;align-items:center}
.al img{width:96px;border-radius:6px}.al span{font-size:12px;color:#aab}.al b{color:#ff8a8a}
.empty{color:#778;font-size:13px}a{color:#7be0b5}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Prompt2Edge</h1><span id=health class=pill>…</span><span id=mode class=pill></span>
<span class=pill id=perf></span><span style="flex:1"></span><a href="/metrics">metrics</a><a href="/status">status</a></header>
<main><section class=cams id=cams></section><aside><h2>Alerts</h2><div id=alerts class=empty>No alerts yet.</div></aside></main>
<script>
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
async function tick(){
  try{
    const s = await (await fetch('/status')).json();
    const up = s.cameras.filter(c=>c.connected).length;
    const h = document.getElementById('health');
    h.textContent = up + '/' + s.cameras.length + ' cameras up'; h.className = 'pill ' + (up==s.cameras.length?'ok':'bad');
    const m = document.getElementById('mode');
    m.textContent = s.shadow ? 'shadow mode: alerts logged, not sent' : 'live: alerts sent';
    m.className = 'pill ' + (s.shadow ? 'shadow' : 'ok');
    document.getElementById('perf').textContent = 'model ' + s.inference_ms_p50 + ' ms/frame · verifier stopped ' + s.verifier_rejected + ' of ' + s.verifier_checked;
    const box = document.getElementById('cams');
    for (const c of s.cameras){
      let el = document.getElementById('cam-'+c.id);
      if(!el){ el = document.createElement('div'); el.className='cam'; el.id='cam-'+c.id;
        el.innerHTML = '<img alt="">'+'<div class=meta></div>'; box.appendChild(el); }
      el.querySelector('img').src = '/cameras/' + encodeURIComponent(c.id) + '/live.jpg?t=' + Date.now();
      el.querySelector('.meta').innerHTML = '<span><b>' + esc(c.id) + '</b> · ' + (c.connected?'up':'DOWN') + '</span><span>' +
        c.analysed_fps_10s + ' fps · p95 ' + c.latency_ms_p95 + ' ms · alerts <b>' + c.alerts + '</b></span>';
    }
  }catch(e){}
}
async function alerts(){
  try{
    const a = await (await fetch('/alerts?limit=20')).json();
    if(!a.length) return;
    document.getElementById('alerts').innerHTML = a.map(x => '<div class=al><img src="/snapshots/' + encodeURIComponent(x.snapshot) +
      '"><div><b>' + esc(x.rule.replace('_',' ')) + '</b><br><span>' + esc(x.camera_id) + ' · ' + esc(x.at_utc.replace('T',' ').slice(0,19)) +
      (x.shadow?' · shadow':'') + '</span></div></div>').join('');
  }catch(e){}
}
tick(); alerts(); setInterval(tick, 1000); setInterval(alerts, 3000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    get_engine()
    return DASHBOARD
