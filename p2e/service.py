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
<meta name=viewport content="width=device-width,initial-scale=1"><title>Prompt2Edge · site safety</title>
<style>
:root{--bg:#0d1014;--panel:#151a21;--line:#232a35;--text:#e8ebf0;--mute:#97a0ae;--ok:#5fd99a;--bad:#ff7d7d;--warn:#f2c94c;--acc:#7cc4ff}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:12px 22px;background:#12161ccc;backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0 8px 0 0;letter-spacing:.2px}h1 small{color:var(--mute);font-weight:400}
.pill{padding:3px 10px;border-radius:99px;font-size:12px;background:var(--line);color:var(--mute);white-space:nowrap}
.pill.ok{background:#11301f;color:var(--ok)}.pill.bad{background:#3a1717;color:var(--bad)}.pill.warn{background:#3b3214;color:var(--warn)}
.sp{flex:1}header a{color:var(--mute);text-decoration:none;font-size:12px}header a:hover{color:var(--text)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;padding:16px 22px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:12px}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:18px;padding:16px 22px 22px}
.cams{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px;align-content:start}
.cam{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.cam.alerting{border-color:var(--bad);box-shadow:0 0 0 1px var(--bad)}
.view{position:relative;background:#000;aspect-ratio:16/9}.view img{width:100%;height:100%;object-fit:contain;display:block}
.off{position:absolute;inset:0;display:none;place-items:center;text-align:center;background:#000c;color:var(--bad);padding:20px}
.cam.down .off{display:grid}.off small{display:block;color:var(--mute);margin-top:6px}
.title{display:flex;align-items:center;gap:8px;padding:9px 12px 0}.dot{width:9px;height:9px;border-radius:50%;background:var(--ok)}
.cam.down .dot{background:var(--bad)}.title b{flex:1}.title em{font-style:normal;color:var(--bad);font-size:12px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;padding:8px 12px 11px;color:var(--mute);font-size:12px}
.stats b{display:block;color:var(--text);font-size:13px;font-variant-numeric:tabular-nums}
aside{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;align-self:start;position:sticky;top:64px;max-height:calc(100vh - 84px);overflow:auto}
aside h2{font-size:14px;margin:2px 0 8px}.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.chip{border:1px solid var(--line);background:none;color:var(--mute);border-radius:99px;padding:3px 10px;font-size:12px;cursor:pointer}
.chip.on{background:var(--acc);border-color:var(--acc);color:#0d1014}
.al{display:flex;gap:10px;padding:8px 0;border-top:1px solid var(--line);align-items:center}
.al img{width:104px;aspect-ratio:16/9;object-fit:cover;border-radius:6px;cursor:zoom-in;background:#000}
.al b{color:var(--bad);text-transform:capitalize}.al span{display:block;font-size:12px;color:var(--mute)}
.empty{color:var(--mute);font-size:13px;padding:8px 0}
#lb{position:fixed;inset:0;background:#000d;display:none;place-items:center;z-index:9;cursor:zoom-out}#lb img{max-width:94vw;max-height:88vh;border-radius:8px}
#lb p{color:var(--text);text-align:center;margin:10px 0 0}
@media(max-width:960px){main{grid-template-columns:1fr}aside{position:static;max-height:none}.cams{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Prompt2Edge <small>site safety</small></h1><span id=health class=pill>connecting…</span><span id=mode class=pill></span>
<span id=model class=pill></span><span class=sp></span><a href="/status">status</a><a href="/metrics">metrics</a><a href="/health">health</a></header>
<section class=kpis>
<div class=kpi><b id=k-up>–</b><span>cameras online</span></div>
<div class=kpi><b id=k-al>–</b><span>alerts since start</span></div>
<div class=kpi><b id=k-ms>–</b><span>model time per frame (median)</span></div>
<div class=kpi><b id=k-vr>–</b><span>false alarms stopped by the second look</span></div>
<div class=kpi><b id=k-ut>–</b><span>running for</span></div>
</section>
<main><section class=cams id=cams></section>
<aside><h2>Alerts</h2><div class=chips id=chips></div><div id=alerts><div class=empty>No alerts yet. People without a hard hat or vest show up here with a snapshot.</div></div></aside></main>
<div id=lb><div><img alt=""><p></p></div></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const nice = r => String(r).replace(/_/g,' ');
const dur = s => { s=Math.floor(s); const h=Math.floor(s/3600), m=Math.floor(s%3600/60); return h? h+'h '+m+'m' : m? m+'m '+(s%60)+'s' : s+'s'; };
let filter = 'all', lastAlerts = [], alertingCams = new Set();
async function tick(){
  try{
    const s = await (await fetch('/status')).json();
    const cams = s.cameras, up = cams.filter(c=>c.connected).length;
    const h = $('health'); h.textContent = up + ' of ' + cams.length + ' cameras online'; h.className = 'pill ' + (up==cams.length?'ok':'bad');
    const m = $('mode'); m.textContent = s.shadow ? 'shadow mode · alerts logged, not sent' : 'live · alerts sent'; m.className = 'pill ' + (s.shadow?'warn':'ok');
    $('model').textContent = 'model ' + s.model;
    $('k-up').textContent = up + ' / ' + cams.length;
    $('k-al').textContent = cams.reduce((a,c)=>a+c.alerts,0);
    $('k-ms').textContent = s.inference_ms_p50 + ' ms';
    $('k-vr').textContent = s.verifier_rejected + ' of ' + s.verifier_checked;
    $('k-ut').textContent = dur(s.uptime_s);
    const box = $('cams');
    for (const c of cams){
      let el = $('cam-'+c.id);
      if(!el){ el = document.createElement('div'); el.className='cam'; el.id='cam-'+c.id;
        el.innerHTML = '<div class=title><i class=dot></i><b></b><em></em></div><div class=view><img alt=""><div class=off></div></div><div class=stats></div>';
        box.appendChild(el); }
      el.classList.toggle('down', !c.connected); el.classList.toggle('alerting', alertingCams.has(c.id));
      el.querySelector('.title b').textContent = c.id;
      el.querySelector('.title em').textContent = alertingCams.has(c.id) ? 'violation in the last minute' : '';
      el.querySelector('.off').innerHTML = 'Camera offline · reconnecting<small>' + esc(c.last_error || 'no frames yet') + '</small>';
      if (c.connected) el.querySelector('img').src = '/cameras/' + encodeURIComponent(c.id) + '/live.jpg?t=' + Date.now();
      el.querySelector('.stats').innerHTML =
        '<div><b>' + c.served_fps_10s + '</b>fps checked</div><div><b>' + c.latency_ms_p95 + ' ms</b>p95 delay</div>' +
        '<div><b>' + c.reconnects + '</b>reconnects</div><div><b>' + c.alerts + '</b>alerts</div>';
    }
  }catch(e){ $('health').textContent='service unreachable'; $('health').className='pill bad'; }
}
function render(){
  const rules = [...new Set(lastAlerts.map(x=>x.rule))];
  $('chips').innerHTML = rules.length ? ['all',...rules].map(r => '<button class="chip' + (r==filter?' on':'') + '" data-r="' + esc(r) + '">' +
    esc(r=='all'?'all':nice(r)) + ' · ' + (r=='all'?lastAlerts.length:lastAlerts.filter(x=>x.rule==r).length) + '</button>').join('') : '';
  const shown = lastAlerts.filter(x => filter=='all' || x.rule==filter);
  if (!shown.length) return;
  $('alerts').innerHTML = shown.map(x => '<div class=al><img loading=lazy src="/snapshots/' + encodeURIComponent(x.snapshot) + '" data-cap="' +
    esc(nice(x.rule) + ' · ' + x.camera_id + ' · ' + x.at_utc.replace('T',' ').slice(0,19) + ' UTC') + '"><div><b>' + esc(nice(x.rule)) +
    '</b><span>' + esc(x.camera_id) + '</span><span>' + esc(x.at_utc.replace('T',' ').slice(0,19)) + ' UTC' + (x.shadow?' · shadow':'') + '</span></div></div>').join('');
}
async function alerts(){
  try{
    lastAlerts = await (await fetch('/alerts?limit=60')).json();
    const now = Date.now(); alertingCams = new Set(lastAlerts.filter(x => now - Date.parse(x.at_utc) < 60000).map(x=>x.camera_id));
    render();
  }catch(e){}
}
$('chips').onclick = e => { const r = e.target.dataset.r; if (r){ filter = r; render(); } };
$('alerts').onclick = e => { if (e.target.tagName=='IMG'){ $('lb').querySelector('img').src = e.target.src; $('lb').querySelector('p').textContent = e.target.dataset.cap; $('lb').style.display='grid'; } };
$('lb').onclick = () => $('lb').style.display='none';
document.onkeydown = e => { if (e.key=='Escape') $('lb').style.display='none'; };
tick(); alerts(); setInterval(tick, 1000); setInterval(alerts, 3000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    get_engine()
    return DASHBOARD
