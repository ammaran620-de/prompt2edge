"""HTTP service around the engine: health, Prometheus metrics, status, alerts, snapshots.

Run:  uvicorn p2e.service:app --host 0.0.0.0 --port 8080   (P2E_SITE=configs/site.yaml)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import time

import hmac

from fastapi import Body, FastAPI, HTTPException, Query, Request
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


OPEN_PATHS = {"/health"}


@app.middleware("http")
async def require_token(request: Request, call_next):
    """Optional access token. With P2E_TOKEN set, every route but /health needs it, sent as
    `Authorization: Bearer <token>`, a `?token=` query (which also sets a cookie for the dashboard),
    or that cookie. Without P2E_TOKEN the service is open, for a trusted network only."""
    token = os.environ.get("P2E_TOKEN")
    if not token or request.url.path in OPEN_PATHS:
        return await call_next(request)
    auth = request.headers.get("authorization", "")
    given = (auth[7:] if auth.lower().startswith("bearer ") else None) \
        or request.query_params.get("token") or request.cookies.get("p2e_token") or ""
    if not hmac.compare_digest(given.encode(), token.encode()):
        return PlainTextResponse("unauthorised: send the access token", status_code=401)
    response = await call_next(request)
    if request.query_params.get("token"):
        response.set_cookie("p2e_token", token, httponly=True, samesite="strict")
    return response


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
def alerts(limit: int = Query(50, ge=1, le=1000), rule: str | None = None, camera: str | None = None,
           review: str | None = None, since: str | None = None):
    """Alert history from the SQLite store (kept across restarts), newest first, with optional filters."""
    return get_engine().sink.store.query(limit=limit, rule=rule, camera=camera, review=review, since=since)


@app.post("/alerts/{alert_id}/review")
def review_alert(alert_id: str, body: dict = Body(...)):
    """Operator verdict on one alert: {"review": "confirmed" | "false_alarm" | "open"}."""
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "read-only demo")
    try:
        ok = get_engine().sink.store.review(alert_id, str(body.get("review")))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not ok:
        raise HTTPException(404, "no such alert")
    return {"alert_id": alert_id, "review": body.get("review")}


@app.get("/reviews")
def reviews():
    """Precision measured by operator reviews, overall and per camera and rule."""
    return get_engine().sink.store.review_stats()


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
    models = model_choices(eng)
    here = Path(eng.cfg.model).resolve()
    choice = next((m["key"] for m in models if Path(m["path"]).resolve() == here), "custom")
    return {"model": choice, "model_label": eng.status()["model"], "shadow": eng.cfg.shadow, "verify": eng.cfg.verify,
            "motion": eng.cfg.motion, "analysis_fps": eng.cfg.analysis_fps,
            "thresholds": dict(zip(eng.spec.class_names, eng.thresholds)),
            "rules": [{"name": r.name, "params": r.params} for r in eng.spec.rules],
            "cameras": [{"id": c.cfg.id, "name": c.cfg.name or c.cfg.id, "rules": c.cfg.rules or "all"} for c in eng.cameras.values()],
            "models": models}


def model_choices(eng: Engine) -> list[dict]:
    """Bundled models plus every registry version. Only models with the running spec's classes can be switched
    to live, because the rules and cameras refer to those classes."""
    from p2e.assets import MODEL, MODEL_ACCURATE
    from p2e.registry import list_models
    ppe = eng.spec.class_names == ["person", "helmet", "vest", "forklift"]
    out = [{"key": "builtin", "title": "Default (YOLO26s)", "path": str(MODEL), "compatible": ppe,
            "desc": "Bundled. 89.8% mAP@50 on 200 test images, 8 cameras per 4-core CPU"},
           {"key": "accurate", "title": "Accurate (YOLO26m)", "path": str(MODEL_ACCURATE), "compatible": ppe,
            "desc": "Bundled. 92.0% mAP@50 on 200 test images, 4 cameras per 4-core CPU"}]
    for m in list_models():
        t = m["test"] or {}
        out.append({"key": m["ref"], "title": m["ref"], "path": str(Path(m["path"]) / "model"),
                    "compatible": m["classes"] == eng.spec.class_names,
                    "desc": f"Trained {str(m['created_utc'])[:10]}. {t.get('map50', 0):.1%} mAP@50 on its test split, "
                            f"{m['speed_ms_per_image']} ms per image. Classes: {', '.join(m['classes'] or [])}"})
    return out


@app.post("/settings/model")
def set_model(choice: str = Body(..., embed=True)):
    """Switch to a bundled or registry model without a restart. Set P2E_READONLY=1 to disable."""
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "settings are read-only on this server")
    eng = get_engine()
    m = next((m for m in model_choices(eng) if m["key"] == choice), None)
    if m is None:
        raise HTTPException(400, "unknown model: use builtin, accurate or a registry name such as site_a@v1")
    if not m["compatible"]:
        raise HTTPException(409, "this model has different classes from the running rules; "
                                 "point a site config at it instead (model: " + choice + ")")
    return eng.switch_model(choice)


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
:root{--bg:#1c1b19;--panel:#262421;--panel2:#302d29;--line:#3e3a34;--text:#f2ead8;--mute:#b8ad99;--ok:#f2ead8;--bad:#e5484d;--warn:#e0a33a;--acc:#f2ead8}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:16px 32px;background:#1c1b19f2;border-bottom:1px solid var(--line)}
h1{font-size:24px;margin:0 8px 0 0;letter-spacing:.2px}h1 small{color:var(--mute);font-weight:400;font-size:17px;margin-left:6px}
.pill{font-size:15px;color:var(--mute);white-space:nowrap}.pill::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--line);margin-right:8px;vertical-align:middle}
.pill.ok{color:var(--text)}.pill.ok::before{background:var(--text)}.pill.bad{color:var(--bad)}.pill.bad::before{background:var(--bad)}.pill.warn{color:var(--warn)}.pill.warn::before{background:var(--warn)}
nav{display:flex;gap:6px;margin-left:auto}nav button{background:none;border:1px solid transparent;color:var(--mute);padding:8px 16px;border-radius:10px;cursor:pointer;font-size:16px}
nav button:hover{color:var(--text)}nav button.on{background:var(--panel);border-color:var(--line);color:var(--text)}
main{padding:28px 32px 40px;max-width:1880px;margin:0 auto}.view{display:none}.view.on{display:block}
.sec{font-size:14px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mute);margin:0 0 14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin-bottom:28px}
.kpi{background:var(--panel);border-radius:14px;padding:18px 20px}.kpi b{display:block;font-size:34px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:15px}
#wallimg{width:100%;aspect-ratio:16/9;display:block;border-radius:14px;background:#000}
.cams{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:22px}
.cam{background:var(--panel);border-radius:14px;overflow:hidden}.cam.down .vw img{opacity:.25}
.title{display:flex;align-items:center;gap:10px;padding:14px 18px;font-size:18px}.dot{width:10px;height:10px;border-radius:50%;background:var(--text)}.cam.down .dot{background:var(--bad)}.title b{flex:1}
.vw{background:#000;aspect-ratio:16/9}.vw img{width:100%;height:100%;object-fit:contain;display:block}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;padding:14px 18px 16px;color:var(--mute);font-size:14px}.stats b{display:block;color:var(--text);font-size:18px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:18px}
.chip{border:1px solid var(--line);background:none;color:var(--mute);border-radius:99px;padding:7px 15px;font-size:15px;cursor:pointer}.chip.on{background:var(--text);border-color:var(--text);color:var(--bg)}
select,.btn{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:8px 14px;font-size:15px}.btn{cursor:pointer}.btn.p{background:var(--text);color:var(--bg);border-color:var(--text);font-weight:700}
table{width:100%;border-collapse:collapse;background:var(--panel);border-radius:14px;overflow:hidden}
th,td{padding:12px 16px;border-bottom:1px solid var(--line);text-align:left;font-size:15px;vertical-align:middle}th{color:var(--mute);font-weight:700;font-size:13px;letter-spacing:.06em;text-transform:uppercase}
tr:last-child td{border-bottom:none}
td img{width:150px;aspect-ratio:16/9;object-fit:cover;border-radius:8px;cursor:zoom-in;background:#000;display:block}
.rule{font-weight:700}.r-no_helmet{color:#e5484d}.r-no_vest{color:#e0a33a}.r-person_near_forklift{color:#be96c8}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:22px}
.card{background:var(--panel);border-radius:14px;padding:22px}.card h3{margin:0 0 14px;font-size:14px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}
.card table{background:none}.card td{padding:10px 0;border-color:var(--line)}
.mopt{display:block;border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:12px;cursor:pointer}.mopt.on{border-color:var(--text);background:var(--panel2)}
.mopt.off{opacity:.55;cursor:not-allowed}.mopt b{display:block;font-size:18px}.mopt span{color:var(--mute);font-size:15px}.note{color:var(--mute);font-size:14px;margin-top:12px}
.empty{color:var(--mute);padding:28px;background:var(--panel);border-radius:14px}
.rv{font:inherit;font-size:14px;background:none;color:var(--text);border:1px solid var(--line);border-radius:999px;padding:6px 12px;cursor:pointer;margin:2px}
.rv:hover{border-color:var(--text)}.rv-done{font-weight:700}.rv-confirmed{color:var(--text)}.rv-false_alarm{color:var(--warn)}
#lb{position:fixed;inset:0;background:#000d;display:none;place-items:center;z-index:9;cursor:zoom-out}#lb img{max-width:94vw;max-height:86vh;border-radius:10px}#lb p{text-align:center;color:var(--text);font-size:16px}
@media(max-width:900px){.cams{grid-template-columns:1fr}nav{margin-left:0;width:100%}header{padding:14px 18px}main{padding:20px 18px}}
</style></head><body>
<header><h1>Prompt2Edge <small>site safety</small></h1><span id=health class=pill>connecting…</span><span id=mode class=pill></span><span id=model class=pill></span>
<nav><button data-v=wall class=on>Video wall</button><button data-v=cams>Cameras</button><button data-v=alerts>Alerts</button><button data-v=settings>Settings</button></nav></header>
<main>
<section class="view on" id=v-wall><h2 class=sec>Video wall</h2><img id=wallimg alt="Video wall: every camera with live detections, latest alerts and the alert timeline"></section>
<section class=view id=v-cams>
<h2 class=sec>Overview</h2><div class=kpis><div class=kpi><b id=k-up>–</b><span>cameras online</span></div><div class=kpi><b id=k-al>–</b><span>alerts since start</span></div>
<div class=kpi><b id=k-ms>–</b><span>model time per frame (median)</span></div><div class=kpi><b id=k-vr>–</b><span>false alarms stopped by the second look</span></div><div class=kpi><b id=k-ut>–</b><span>running for</span></div></div>
<h2 class=sec>Cameras</h2><div class=cams id=cams></div></section>
<section class=view id=v-alerts>
<h2 class=sec>Alert history</h2><div class=bar><span id=chips></span><select id=camsel><option value="">all cameras</option></select><span style="flex:1"></span><button class=btn id=csv>Download CSV</button></div>
<div class=note id=revstat style="margin:0 0 14px"></div>
<div id=atable><div class=empty>No alerts yet. People without a hard hat or vest show up here with a snapshot.</div></div></section>
<section class=view id=v-settings><h2 class=sec>Settings</h2><div class=grid2>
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
  $('atable').innerHTML = '<table><thead><tr><th>Snapshot</th><th>Violation</th><th>Camera</th><th>Person</th><th>Time (UTC)</th><th>Sent</th><th>Review</th></tr></thead><tbody>' +
    rows.map(a => '<tr><td><img loading=lazy src="/snapshots/'+encodeURIComponent(a.snapshot)+'" data-cap="'+esc(nice(a.rule)+' · '+(camNames[a.camera_id]||a.camera_id)+' · '+a.at_utc.slice(11,19)+' UTC')+'"></td>'+
      '<td class="rule r-'+esc(a.rule)+'">'+esc(nice(a.rule))+'</td><td>'+esc(camNames[a.camera_id]||a.camera_id)+'</td><td>#'+esc(a.track_id)+'</td><td>'+esc(a.at_utc.replace('T',' ').slice(0,19))+
      '</td><td>'+(a.shadow?'no (shadow mode)':'yes')+'</td><td>'+reviewCell(a)+'</td></tr>').join('') + '</tbody></table>';
}
function reviewCell(a){
  if (a.review && a.review != 'open') return '<span class="rv-done rv-'+esc(a.review)+'">'+(a.review=='confirmed'?'Confirmed':'False alarm')+'</span> <button class=rv data-id="'+esc(a.alert_id)+'" data-s=open>Undo</button>';
  return '<button class=rv data-id="'+esc(a.alert_id)+'" data-s=confirmed>Confirm</button><button class=rv data-id="'+esc(a.alert_id)+'" data-s=false_alarm>False alarm</button>'; }
async function reviewStats(){ try{ const r = (await (await fetch('/reviews')).json()).overall;
  $('revstat').textContent = r.reviewed ? r.reviewed+' alerts reviewed: '+r.confirmed+' confirmed, '+r.false_alarm+' false alarms ('+Math.round(100*r.precision)+'% right)' : 'Mark alerts as confirmed or false alarm to measure accuracy on this site.'; }catch(e){} }
$('atable').addEventListener('click', async e => { const b = e.target.closest('.rv'); if (!b) return; e.stopPropagation();
  const r = await fetch('/alerts/'+encodeURIComponent(b.dataset.id)+'/review', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({review: b.dataset.s})});
  if (r.ok){ const a = alertsCache.find(x => x.alert_id == b.dataset.id); if (a) a.review = b.dataset.s; renderAlerts(); reviewStats(); } });
async function alerts(){ try{ alertsCache = await (await fetch('/alerts?limit=500')).json(); if (view=='alerts'){ renderAlerts(); reviewStats(); } }catch(e){} }
$('chips').onclick = e => { if (e.target.dataset.r){ rule = e.target.dataset.r; renderAlerts(); } };
$('camsel').onchange = renderAlerts;
$('csv').onclick = () => { const rows = [['time_utc','camera','violation','person','snapshot','sent','review']].concat(filtered().map(a => [a.at_utc, camNames[a.camera_id]||a.camera_id, a.rule, a.track_id, a.snapshot, a.shadow?'no':'yes', a.review||'open']));
  const blob = new Blob([rows.map(r => r.map(v => '"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\\n')], {type:'text/csv'});
  const u = URL.createObjectURL(blob), l = document.createElement('a'); l.href = u; l.download = 'p2e_alerts.csv'; l.click(); URL.revokeObjectURL(u); };
async function loadSettings(){
  try{ settings = await (await fetch('/settings')).json(); }catch(e){ return; }
  pick = pick || settings.model;
  $('mopts').innerHTML = settings.models.map(m => '<label class="mopt'+(m.key==pick?' on':'')+(m.compatible?'':' off')+'" data-m="'+esc(m.key)+'"><b>'+esc(m.title)+
    (m.key==settings.model?' · running':'')+'</b><span>'+esc(m.desc)+(m.compatible?'':'. Different classes: start it from a site config')+'</span></label>').join('');
  $('thr').innerHTML = '<table><tbody>'+Object.entries(settings.thresholds).map(([k,v]) => '<tr><td>'+esc(k)+'</td><td>'+Number(v).toFixed(2)+'</td></tr>').join('')+'</tbody></table>';
  $('rules').innerHTML = '<table><tbody>'+settings.rules.map(r => '<tr><td class="rule r-'+esc(r.name)+'">'+esc(nice(r.name))+'</td><td>'+esc(Object.entries(r.params).filter(([k])=>k!='polygon').map(([k,v])=>k+' '+v).join(', '))+'</td></tr>').join('')+'</tbody></table>';
  $('camlist').innerHTML = '<table><tbody>'+settings.cameras.map(c => '<tr><td>'+esc(c.name)+'</td><td>'+esc(Array.isArray(c.rules)?c.rules.map(nice).join(', '):'all rules')+'</td></tr>').join('')+'</tbody></table>';
  $('modeinfo').innerHTML = '<table><tbody><tr><td>Alerts</td><td>'+(settings.shadow?'shadow mode: logged, not sent':'live: sent to the webhook')+'</td></tr><tr><td>Second look</td><td>'+(settings.verify?'on':'off')+
    '</td></tr><tr><td>Motion gate</td><td>'+(settings.motion?'on':'off')+'</td></tr><tr><td>Analysis rate</td><td>'+settings.analysis_fps+' fps per camera</td></tr></tbody></table>';
}
$('mopts').onclick = e => { const l = e.target.closest('.mopt'); if (l && !l.classList.contains('off')){ pick = l.dataset.m; loadSettings(); } };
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
