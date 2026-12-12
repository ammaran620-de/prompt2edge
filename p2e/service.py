"""HTTP service around the engine: health, Prometheus metrics, status, alerts, snapshots.

Run:  uvicorn p2e.service:app --host 0.0.0.0 --port 8080   (P2E_SITE=configs/site.yaml)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import time

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse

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


@app.get("/wall.jpg")
def wall_jpg():
    """The whole operator screen (camera grid, alerts, counters, timeline) as one 1920x1080 image."""
    from p2e.runtime.wall import encode_jpeg, render
    return Response(encode_jpeg(render(get_engine())), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/wall.mjpg")
def wall_mjpg(fps: float = Query(2.0, gt=0, le=10)):
    """The same screen as a continuous MJPEG stream, for a TV or video-wall browser."""
    from p2e.runtime.wall import encode_jpeg, render
    eng = get_engine()

    def frames():
        while True:
            jpg = encode_jpeg(render(eng), 75)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1.0 / fps)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/settings")
def settings():
    eng = get_engine()
    from p2e.assets import MODEL, MODEL_ACCURATE
    choice = "accurate" if Path(eng.cfg.model) == MODEL_ACCURATE else "builtin" if Path(eng.cfg.model) == MODEL else "custom"
    return {"model": choice, "model_label": eng.status()["model"], "shadow": eng.cfg.shadow, "verify": eng.cfg.verify,
            "motion": eng.cfg.motion, "analysis_fps": eng.cfg.analysis_fps,
            "thresholds": dict(zip(eng.spec.class_names, eng.thresholds)),
            "rules": [{"name": r.name, "params": r.params} for r in eng.spec.rules],
            "cameras": [{"id": c.cfg.id, "name": c.cfg.name or c.cfg.id, "rules": c.cfg.rules or "all"} for c in eng.cameras.values()],
            "models": {"builtin": "YOLO26s INT8: 89.8% mAP@50, 8 cameras per 4-core CPU",
                       "accurate": "YOLO26m INT8: 92.0% mAP@50, 4 cameras per 4-core CPU"}}


@app.post("/settings/model")
def set_model(choice: str = Body(..., embed=True)):
    """Switch between the bundled models without a restart. Set P2E_READONLY=1 to disable."""
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "settings are read-only on this server")
    if choice not in ("builtin", "accurate"):
        raise HTTPException(400, "choice must be builtin or accurate")
    return get_engine().switch_model(choice)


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
:root{--bg:#0d1014;--panel:#151a21;--panel2:#1b212a;--line:#232a35;--text:#e8ebf0;--mute:#97a0ae;--ok:#5fd99a;--bad:#ff6b6b;--warn:#f2c94c;--acc:#7cc4ff}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 22px;background:#12161ccc;backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0 6px 0 0}h1 small{color:var(--mute);font-weight:400}
.pill{padding:3px 10px;border-radius:99px;font-size:12px;background:var(--line);color:var(--mute);white-space:nowrap}
.pill.ok{background:#11301f;color:var(--ok)}.pill.bad{background:#3a1717;color:var(--bad)}.pill.warn{background:#3b3214;color:var(--warn)}
nav{display:flex;gap:4px;margin-left:auto}nav button{background:none;border:1px solid transparent;color:var(--mute);padding:6px 12px;border-radius:8px;cursor:pointer;font-size:13px}
nav button.on{background:var(--panel2);border-color:var(--line);color:var(--text)}
main{padding:16px 22px 22px}.view{display:none}.view.on{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:14px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:12px}
#wallimg{width:100%;max-width:1920px;aspect-ratio:16/9;display:block;margin:0 auto;border-radius:10px;border:1px solid var(--line);background:#000}
.cams{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px}
.cam{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}.cam.down .vw img{opacity:.25}
.title{display:flex;align-items:center;gap:8px;padding:9px 12px}.dot{width:9px;height:9px;border-radius:50%;background:var(--ok)}.cam.down .dot{background:var(--bad)}.title b{flex:1}
.vw{background:#000;aspect-ratio:16/9}.vw img{width:100%;height:100%;object-fit:contain;display:block}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;padding:8px 12px 11px;color:var(--mute);font-size:12px}.stats b{display:block;color:var(--text);font-size:13px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
.chip{border:1px solid var(--line);background:none;color:var(--mute);border-radius:99px;padding:4px 11px;font-size:12px;cursor:pointer}.chip.on{background:var(--acc);border-color:var(--acc);color:#0d1014}
select,.btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:13px}.btn{cursor:pointer}.btn.p{background:var(--acc);color:#0d1014;border-color:var(--acc);font-weight:600}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:13px;vertical-align:middle}th{color:var(--mute);font-weight:600;background:var(--panel2)}
td img{width:120px;aspect-ratio:16/9;object-fit:cover;border-radius:6px;cursor:zoom-in;background:#000;display:block}
.rule{font-weight:600;text-transform:capitalize}.r-no_helmet{color:#ff6b6b}.r-no_vest{color:#ffa748}.r-person_near_forklift{color:#ba8cff}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}.card h3{margin:0 0 10px;font-size:15px}
.mopt{display:block;border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:10px;cursor:pointer}.mopt.on{border-color:var(--acc);background:#13202c}
.mopt b{display:block}.mopt span{color:var(--mute);font-size:12px}.note{color:var(--mute);font-size:12px;margin-top:8px}
.empty{color:var(--mute);padding:16px}
#lb{position:fixed;inset:0;background:#000d;display:none;place-items:center;z-index:9;cursor:zoom-out}#lb img{max-width:94vw;max-height:86vh;border-radius:8px}#lb p{text-align:center;color:var(--text)}
@media(max-width:900px){.cams{grid-template-columns:1fr}nav{margin-left:0;width:100%}}
</style></head><body>
<header><h1>Prompt2Edge <small>site safety</small></h1><span id=health class=pill>connecting…</span><span id=mode class=pill></span><span id=model class=pill></span>
<nav><button data-v=wall class=on>Video wall</button><button data-v=cams>Cameras</button><button data-v=alerts>Alerts</button><button data-v=settings>Settings</button></nav></header>
<main>
<section class="view on" id=v-wall><img id=wallimg alt="Video wall: every camera with live detections, latest alerts and the alert timeline"></section>
<section class=view id=v-cams>
<div class=kpis><div class=kpi><b id=k-up>–</b><span>cameras online</span></div><div class=kpi><b id=k-al>–</b><span>alerts since start</span></div>
<div class=kpi><b id=k-ms>–</b><span>model time per frame (median)</span></div><div class=kpi><b id=k-vr>–</b><span>false alarms stopped by the second look</span></div><div class=kpi><b id=k-ut>–</b><span>running for</span></div></div>
<div class=cams id=cams></div></section>
<section class=view id=v-alerts>
<div class=bar><span id=chips></span><select id=camsel><option value="">all cameras</option></select><span style="flex:1"></span><button class=btn id=csv>Download CSV</button></div>
<div id=atable><div class=empty>No alerts yet. People without a hard hat or vest show up here with a snapshot.</div></div></section>
<section class=view id=v-settings><div class=grid2>
<div class=card><h3>Detection model</h3><div id=mopts></div><button class="btn p" id=apply>Switch model</button><div class=note id=mnote>Switching takes a few seconds and needs no restart. Thresholds change with the model; rules and cameras stay.</div></div>
<div class=card><h3>Thresholds</h3><div id=thr></div><h3 style="margin-top:16px">Rules</h3><div id=rules></div></div>
<div class=card><h3>Cameras</h3><div id=camlist></div><h3 style="margin-top:16px">Mode</h3><div id=modeinfo></div></div>
</div></section>
</main>
<div id=lb><div><img alt=""><p></p></div></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const nice = r => ({no_helmet:'no hard hat', no_vest:'no vest', person_near_forklift:'near forklift'}[r] || String(r).replace(/_/g,' '));
const dur = s => { s=Math.floor(s); const h=Math.floor(s/3600), m=Math.floor(s%3600/60); return h? h+'h '+m+'m' : m? m+'m '+(s%60)+'s' : s+'s'; };
let view = 'wall', camNames = {}, alertsCache = [], rule = 'all', settings = null, pick = null;
function show(v){ view = v; document.querySelectorAll('nav button').forEach(b => b.classList.toggle('on', b.dataset.v==v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id=='v-'+v));
  $('wallimg').src = v=='wall' ? '/wall.mjpg?fps=2&t=' + Date.now() : '';
  if (v=='settings') loadSettings(); if (v=='alerts') renderAlerts(); }
document.querySelector('nav').onclick = e => { if (e.target.dataset.v) show(e.target.dataset.v); };
async function tick(){
  try{
    const s = await (await fetch('/status')).json(), cams = s.cameras, up = cams.filter(c=>c.connected).length;
    $('health').textContent = up+' of '+cams.length+' cameras online'; $('health').className = 'pill '+(up==cams.length?'ok':'bad');
    $('mode').textContent = s.shadow ? 'shadow mode · alerts logged, not sent' : 'live · alerts sent'; $('mode').className = 'pill '+(s.shadow?'warn':'ok');
    $('model').textContent = 'model ' + s.model;
    cams.forEach(c => camNames[c.id] = c.name || c.id);
    if (view != 'cams') return;
    $('k-up').textContent = up+' / '+cams.length; $('k-al').textContent = cams.reduce((a,c)=>a+c.alerts,0);
    $('k-ms').textContent = s.inference_ms_p50+' ms'; $('k-vr').textContent = s.verifier_rejected+' of '+s.verifier_checked; $('k-ut').textContent = dur(s.uptime_s);
    for (const c of cams){
      let el = $('cam-'+c.id);
      if(!el){ el = document.createElement('div'); el.className='cam'; el.id='cam-'+c.id;
        el.innerHTML = '<div class=title><i class=dot></i><b></b></div><div class=vw><img alt=""></div><div class=stats></div>'; $('cams').appendChild(el); }
      el.classList.toggle('down', !c.connected); el.querySelector('.title b').textContent = c.name || c.id;
      if (c.connected) el.querySelector('img').src = '/cameras/'+encodeURIComponent(c.id)+'/live.jpg?t='+Date.now();
      el.querySelector('.stats').innerHTML = '<div><b>'+c.served_fps_10s+'</b>fps checked</div><div><b>'+c.latency_ms_p95+' ms</b>p95 delay</div><div><b>'+c.people_now+
        '</b>people now</div><div><b>'+c.reconnects+'</b>reconnects</div><div><b>'+c.alerts+'</b>alerts</div>';
    }
  }catch(e){ $('health').textContent='service unreachable'; $('health').className='pill bad'; }
}
function filtered(){ const cam = $('camsel').value; return alertsCache.filter(a => (rule=='all'||a.rule==rule) && (!cam||a.camera_id==cam)); }
function renderAlerts(){
  const rules = [...new Set(alertsCache.map(a=>a.rule))];
  $('chips').innerHTML = ['all',...rules].map(r => '<button class="chip'+(r==rule?' on':'')+'" data-r="'+esc(r)+'">'+esc(r=='all'?'all':nice(r))+' · '+
    (r=='all'?alertsCache.length:alertsCache.filter(a=>a.rule==r).length)+'</button> ').join('');
  const sel = $('camsel'), have = new Set([...sel.options].map(o=>o.value));
  Object.keys(camNames).forEach(id => { if(!have.has(id)){ const o=document.createElement('option'); o.value=id; o.textContent=camNames[id]; sel.appendChild(o);} });
  const rows = filtered();
  if (!rows.length) return;
  $('atable').innerHTML = '<table><thead><tr><th>Snapshot</th><th>Violation</th><th>Camera</th><th>Person</th><th>Time (UTC)</th><th>Sent</th></tr></thead><tbody>' +
    rows.map(a => '<tr><td><img loading=lazy src="/snapshots/'+encodeURIComponent(a.snapshot)+'" data-cap="'+esc(nice(a.rule)+' · '+(camNames[a.camera_id]||a.camera_id)+' · '+a.at_utc.slice(11,19)+' UTC')+'"></td>'+
      '<td class="rule r-'+esc(a.rule)+'">'+esc(nice(a.rule))+'</td><td>'+esc(camNames[a.camera_id]||a.camera_id)+'</td><td>#'+esc(a.track_id)+'</td><td>'+esc(a.at_utc.replace('T',' ').slice(0,19))+
      '</td><td>'+(a.shadow?'no (shadow mode)':'yes')+'</td></tr>').join('') + '</tbody></table>';
}
async function alerts(){ try{ alertsCache = await (await fetch('/alerts?limit=200')).json(); if (view=='alerts') renderAlerts(); }catch(e){} }
$('chips').onclick = e => { if (e.target.dataset.r){ rule = e.target.dataset.r; renderAlerts(); } };
$('camsel').onchange = renderAlerts;
$('csv').onclick = () => { const rows = [['time_utc','camera','violation','person','snapshot','sent']].concat(filtered().map(a => [a.at_utc, camNames[a.camera_id]||a.camera_id, a.rule, a.track_id, a.snapshot, a.shadow?'no':'yes']));
  const blob = new Blob([rows.map(r => r.map(v => '"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\\n')], {type:'text/csv'});
  const u = URL.createObjectURL(blob), l = document.createElement('a'); l.href = u; l.download = 'p2e_alerts.csv'; l.click(); URL.revokeObjectURL(u); };
async function loadSettings(){
  try{ settings = await (await fetch('/settings')).json(); }catch(e){ return; }
  pick = pick || settings.model;
  $('mopts').innerHTML = Object.entries(settings.models).map(([k,v]) => '<label class="mopt'+(k==pick?' on':'')+'" data-m="'+k+'"><b>'+(k=='builtin'?'Default':'Accurate')+
    (k==settings.model?' · running':'')+'</b><span>'+esc(v)+'</span></label>').join('');
  $('thr').innerHTML = '<table><tbody>'+Object.entries(settings.thresholds).map(([k,v]) => '<tr><td>'+esc(k)+'</td><td>'+Number(v).toFixed(2)+'</td></tr>').join('')+'</tbody></table>';
  $('rules').innerHTML = '<table><tbody>'+settings.rules.map(r => '<tr><td class="rule r-'+esc(r.name)+'">'+esc(nice(r.name))+'</td><td>'+esc(Object.entries(r.params).filter(([k])=>k!='polygon').map(([k,v])=>k+' '+v).join(', '))+'</td></tr>').join('')+'</tbody></table>';
  $('camlist').innerHTML = '<table><tbody>'+settings.cameras.map(c => '<tr><td>'+esc(c.name)+'</td><td>'+esc(Array.isArray(c.rules)?c.rules.map(nice).join(', '):'all rules')+'</td></tr>').join('')+'</tbody></table>';
  $('modeinfo').innerHTML = '<table><tbody><tr><td>Alerts</td><td>'+(settings.shadow?'shadow mode: logged, not sent':'live: sent to the webhook')+'</td></tr><tr><td>Second look</td><td>'+(settings.verify?'on':'off')+
    '</td></tr><tr><td>Motion gate</td><td>'+(settings.motion?'on':'off')+'</td></tr><tr><td>Analysis rate</td><td>'+settings.analysis_fps+' fps per camera</td></tr></tbody></table>';
}
$('mopts').onclick = e => { const l = e.target.closest('.mopt'); if (l){ pick = l.dataset.m; loadSettings(); } };
$('apply').onclick = async () => { if (!pick || !settings || pick==settings.model) return; $('mnote').textContent = 'Switching…';
  try{ const r = await fetch('/settings/model', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({choice: pick})});
    const j = await r.json(); $('mnote').textContent = r.ok ? 'Now running '+j.model+'.' : 'Not switched: '+(j.detail||r.status); }catch(e){ $('mnote').textContent = 'Not switched: service unreachable.'; }
  loadSettings(); };
$('atable').onclick = e => { if (e.target.tagName=='IMG'){ $('lb').querySelector('img').src = e.target.src; $('lb').querySelector('p').textContent = e.target.dataset.cap; $('lb').style.display='grid'; } };
$('lb').onclick = () => $('lb').style.display='none'; document.onkeydown = e => { if (e.key=='Escape') $('lb').style.display='none'; };
show('wall'); tick(); alerts(); setInterval(tick, 1000); setInterval(alerts, 3000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    get_engine()
    return DASHBOARD
