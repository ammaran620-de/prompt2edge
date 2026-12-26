"""HTTP service around the engine: health, Prometheus metrics, status, alerts, snapshots, dashboard.

One service can run more than one detection system side by side, each its own engine: the site-safety
system from the site config, and optionally a second system built by `p2e build` (the showcase, see
p2e/showcase.py). Every endpoint takes `?system=<key>`; without it the first system answers.

Run:  uvicorn p2e.service:app --host 0.0.0.0 --port 8080   (P2E_SITE=configs/site.yaml, optional P2E_SHOWCASE=bundled)
"""
from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse

from p2e.runtime.engine import Engine, SiteConfig, camera_rules

STALE_AFTER_S = 10.0
_engines: dict[str, Engine] = {}
_cards: dict[str, dict] = {}


def get_engine(system: str | None = None) -> Engine:
    if not _engines:
        raise HTTPException(503, "engine not started")
    if system in (None, ""):
        return next(iter(_engines.values()))
    if system not in _engines:
        raise HTTPException(404, f"no such system: {system} (have {', '.join(_engines)})")
    return _engines[system]


def _key(system: str | None) -> str:
    return system or next(iter(_engines), "safety")


@asynccontextmanager
async def lifespan(app: FastAPI):
    site = os.environ.get("P2E_SITE")
    if site:
        _engines["safety"] = Engine(SiteConfig.load(site)).start()
    ref = os.environ.get("P2E_SHOWCASE")
    if ref:
        from p2e.showcase import start
        got = start(None if ref in ("1", "bundled") else ref)
        if got:
            attach_showcase(*got)
    yield
    for eng in _engines.values():
        eng.stop()
    _engines.clear()
    _cards.clear()


app = FastAPI(title="Prompt2Edge", version="1.1.0", lifespan=lifespan)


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


def attach(engine: Engine, key: str = "safety") -> None:
    """Use an already-running engine (tests, benchmarks). The first one attached is the default system."""
    _engines[key] = engine


def attach_showcase(engine: Engine, card: dict) -> str:
    """Add a second system built by `p2e build`, with its build card; returns its key."""
    key = str(card.get("name") or "showcase")
    _engines[key] = engine
    _cards[key] = card
    return key


def detach_all() -> None:
    _engines.clear()
    _cards.clear()


def _display(eng: Engine) -> dict:
    d = eng.spec.display or {}
    subject = d.get("subject") or ["person", "people"]
    return {"title": d.get("title") or "Site safety", "subject": subject, "event": d.get("event") or "alert"}


@app.get("/systems")
def systems():
    """The detection systems this service runs, for the dashboard's toggle."""
    out = []
    for key, eng in _engines.items():
        card = _cards.get(key)
        item = {"key": key, **_display(eng), "classes": eng.spec.class_names, "cameras": len(eng.cameras),
                "built": card is not None}
        if card:
            t = card.get("test_int8") or card.get("test") or {}
            item["accuracy"] = {"map50": t.get("map50"), "test_images": (card.get("dataset", {}).get("split") or {}).get("test")}
        out.append(item)
    return out


@app.get("/card")
def model_card(system: str | None = None):
    """Build card of a system made by `p2e build`: data, split, training and held-out test results."""
    get_engine(system)
    card = _cards.get(_key(system))
    if card is None:
        raise HTTPException(404, "this system has no build card")
    return card


@app.get("/health")
def health():
    """200 when every camera of every system delivered a frame recently; 503 otherwise."""
    if not _engines:
        raise HTTPException(503, "engine not started")
    now = time.monotonic()
    stale = [(f"{k}/" if len(_engines) > 1 else "") + c.cfg.id for k, eng in _engines.items() for c in eng.cameras.values()
             if not c.stream.stats.connected or now - c.stream.stats.last_frame_at > STALE_AFTER_S]
    if stale:
        raise HTTPException(503, {"status": "degraded", "stale_cameras": stale})
    return {"status": "ok", "cameras": sum(len(e.cameras) for e in _engines.values()), "systems": list(_engines)}


@app.get("/status")
def status(system: str | None = None):
    return {**get_engine(system).status(), "system": _key(system)}


@app.get("/alerts")
def alerts(limit: int = Query(50, ge=1, le=1000), rule: str | None = None, camera: str | None = None,
           review: str | None = None, since: str | None = None, system: str | None = None):
    """Alert history from the SQLite store (kept across restarts), newest first, with optional filters."""
    return get_engine(system).sink.store.query(limit=limit, rule=rule, camera=camera, review=review, since=since)


@app.post("/alerts/{alert_id}/review")
def review_alert(alert_id: str, body: dict = Body(...), system: str | None = None):
    """Operator verdict on one alert: {"review": "confirmed" | "false_alarm" | "open"}."""
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "read-only demo")
    try:
        ok = get_engine(system).sink.store.review(alert_id, str(body.get("review")))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not ok:
        raise HTTPException(404, "no such alert")
    return {"alert_id": alert_id, "review": body.get("review")}


@app.get("/reviews")
def reviews(system: str | None = None):
    """Precision measured by operator reviews, overall and per camera and rule."""
    return get_engine(system).sink.store.review_stats()


@app.get("/snapshots/{name}")
def snapshot(name: str, system: str | None = None):
    eng = get_engine(system)
    base = (eng.sink.out_dir / "snapshots").resolve()
    path = (base / name).resolve()
    if path.parent != base or not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/clips/{name}")
def clip(name: str, system: str | None = None):
    """The video kept with an alert, from a few seconds before it to a few after. 404 until it is complete."""
    eng = get_engine(system)
    base = (eng.sink.out_dir / "clips").resolve()
    path = (base / name).resolve()
    if path.parent != base or not path.is_file() or path.name.startswith(".") or path.suffix not in (".mp4", ".webm"):
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="video/mp4" if path.suffix == ".mp4" else "video/webm")


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text format, written by hand to keep one source of truth (status()). Every series
    carries a `system` label."""
    if not _engines:
        raise HTTPException(503, "engine not started")
    lines = []
    keys = [("analysed", "counter"), ("skipped_motion", "counter"), ("alerts", "counter"),
            ("reconnects", "counter"), ("analysed_fps_10s", "gauge"), ("latency_ms_p95", "gauge")]
    stats = {k: e.status() for k, e in _engines.items()}
    lines.append("# TYPE p2e_inference_ms_p50 gauge")
    lines += [f'p2e_inference_ms_p50{{system="{k}"}} {s["inference_ms_p50"]}' for k, s in stats.items()]
    lines.append("# TYPE p2e_batches_total counter")
    lines += [f'p2e_batches_total{{system="{k}"}} {s["batches"]}' for k, s in stats.items()]
    for key, kind in keys:
        lines.append(f"# TYPE p2e_camera_{key} {kind}")
        for k, s in stats.items():
            lines += [f'p2e_camera_{key}{{system="{k}",camera="{c["id"]}"}} {c[key]}' for c in s["cameras"]]
    lines.append("# TYPE p2e_camera_up gauge")
    for k, s in stats.items():
        lines += [f'p2e_camera_up{{system="{k}",camera="{c["id"]}"}} {int(c["connected"])}' for c in s["cameras"]]
    return "\n".join(lines) + "\n"


def wall_image(system: str | None = None, quality: int = 85) -> bytes:
    """The operator screen of one system; with two systems it carries the toggle and, for a built
    system, its held-out test score in place of the second-look line."""
    from p2e.runtime.wall import encode_jpeg, render
    eng, key = get_engine(system), _key(system)
    views = [(_display(e)["title"], k == key) for k, e in _engines.items()] if len(_engines) > 1 else None
    note = None
    card = _cards.get(key)
    if card:
        t = card.get("test_int8") or card.get("test") or {}
        n = (card.get("dataset", {}).get("split") or {}).get("test")
        note = f"Test score {t.get('map50', 0):.1%} mAP@50, {n} photos"
    return encode_jpeg(render(eng, views=views, note=note), quality)


@app.get("/wall.jpg")
def wall_jpg(system: str | None = None):
    """The whole operator screen (camera grid, events, counters, timeline) as one 1920x1080 image."""
    return Response(wall_image(system), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/wall.mjpg")
def wall_mjpg(fps: float = Query(2.0, gt=0, le=10), system: str | None = None):
    """The same screen as a continuous MJPEG stream, for a TV or video-wall browser."""
    get_engine(system)

    def frames():
        while True:
            jpg = wall_image(system, 75)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1.0 / fps)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/settings")
def settings(system: str | None = None):
    eng = get_engine(system)
    models = model_choices(eng)
    here = Path(eng.cfg.model).resolve()
    choice = next((m["key"] for m in models if Path(m["path"]).resolve() == here), "custom")
    return {"model": choice, "model_label": eng.status()["model"], "shadow": eng.cfg.shadow, "verify": eng.cfg.verify,
            "motion": eng.cfg.motion, "analysis_fps": eng.cfg.analysis_fps,
            "thresholds": dict(zip(eng.spec.class_names, eng.thresholds)),
            "rules": [{"name": r.name, "label": r.params.get("label"), "params": r.params} for r in eng.spec.rules],
            "cameras": [{"id": c.cfg.id, "name": c.cfg.name or c.cfg.id, "rules": c.cfg.rules or "all",
                         "zones": c.cfg.zones, "zone_rules": zone_rules(eng, c)} for c in eng.cameras.values()],
            "readonly": os.environ.get("P2E_READONLY") == "1", "models": models}


def zone_rules(eng: Engine, cam) -> list[dict]:
    """Rules this camera can have a zone for: the ones it lists, or every rule when it lists none."""
    names = cam.cfg.rules if cam.cfg.rules is not None else [r.name for r in eng.spec.rules]
    running = {r.name for r in camera_rules(cam.cfg, eng.spec)}
    return [{"name": r.name, "kind": r.kind, "label": r.params.get("label"), "running": r.name in running}
            for r in eng.spec.rules if r.name in names]


def model_choices(eng: Engine) -> list[dict]:
    """Bundled models plus every registry version. Only models with the running spec's classes can be switched
    to live, because the rules and cameras refer to those classes."""
    from p2e.assets import MODEL, MODEL_ACCURATE
    from p2e.registry import list_models
    ppe = eng.spec.class_names == ["person", "helmet", "vest", "forklift"]
    out = [{"key": "builtin", "title": "Default (YOLO26s)", "path": str(MODEL), "compatible": ppe,
            "desc": "Bundled. 90.1% mAP@50 on 200 test images, 8 cameras per 4-core CPU"},
           {"key": "accurate", "title": "Accurate (YOLO26m)", "path": str(MODEL_ACCURATE), "compatible": ppe,
            "desc": "Bundled. 92.0% mAP@50 on 200 test images, 4 cameras per 4-core CPU"}]
    here = Path(eng.cfg.model).resolve()
    if not ppe:
        out.insert(0, {"key": "running", "title": "Built model (running)", "path": str(here), "compatible": True,
                       "desc": "Trained with p2e build. Classes: " + ", ".join(eng.spec.class_names)})
    for m in list_models():
        t = m["test"] or {}
        out.append({"key": m["ref"], "title": m["ref"], "path": str(Path(m["path"]) / "model"),
                    "compatible": m["classes"] == eng.spec.class_names,
                    "desc": f"Trained {str(m['created_utc'])[:10]}. {t.get('map50', 0):.1%} mAP@50 on its test split, "
                            f"{m['speed_ms_per_image']} ms per image. Classes: {', '.join(m['classes'] or [])}"})
    return out


@app.post("/settings/model")
def set_model(choice: str = Body(..., embed=True), system: str | None = None):
    """Switch to a bundled or registry model without a restart. Set P2E_READONLY=1 to disable."""
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "settings are read-only on this server")
    eng = get_engine(system)
    m = next((m for m in model_choices(eng) if m["key"] == choice), None)
    if m is None:
        raise HTTPException(400, "unknown model: use builtin, accurate or a registry name such as site_a@v1")
    if not m["compatible"]:
        raise HTTPException(409, "this model has different classes from the running rules; "
                                 "point a site config at it instead (model: " + choice + ")")
    if choice == "running":
        return {"model": eng.status()["model"]}
    return eng.switch_model(choice)


@app.get("/cameras/{cam_id}/frame.jpg")
def raw_frame(cam_id: str, system: str | None = None):
    """Latest camera frame without any drawing, for placing a zone."""
    import cv2
    cam = get_engine(system).cameras.get(cam_id)
    pkt = cam.stream.latest() if cam is not None else None
    if pkt is None:
        raise HTTPException(404, "no frame yet")
    ok, buf = cv2.imencode(".jpg", pkt.frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _zone_change(cam_id: str, rule: str, polygon, system: str | None):
    if os.environ.get("P2E_READONLY") == "1":
        raise HTTPException(403, "settings are read-only on this server")
    eng = get_engine(system)
    if cam_id not in eng.cameras:
        raise HTTPException(404, "unknown camera")
    try:
        return eng.set_zone(cam_id, rule, polygon)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.put("/cameras/{cam_id}/zones/{rule}")
def put_zone(cam_id: str, rule: str, polygon: list = Body(..., embed=True), system: str | None = None):
    """Save a zone (points as shares of the frame) for one rule on one camera. Set P2E_READONLY=1 to disable."""
    return _zone_change(cam_id, rule, polygon, system)


@app.delete("/cameras/{cam_id}/zones/{rule}")
def delete_zone(cam_id: str, rule: str, system: str | None = None):
    return _zone_change(cam_id, rule, None, system)


@app.get("/cameras/{cam_id}/live.jpg")
def live(cam_id: str, system: str | None = None):
    """Latest analysed frame of a camera, annotated (green when fine, red or the class colour while alerting)."""
    cam = get_engine(system).cameras.get(cam_id)
    if cam is None or cam.live_jpeg is None:
        raise HTTPException(404, "no frame yet")
    return Response(cam.live_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


DASHBOARD = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Prompt2Edge</title>
<style>
:root{--bg:#1c1b19;--panel:#262421;--panel2:#302d29;--line:#3e3a34;--text:#f2ead8;--mute:#b8ad99;--ok:#f2ead8;--bad:#e5484d;--warn:#e0a33a;--acc:#f2ead8}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:16px 32px;background:#1c1b19f2;border-bottom:1px solid var(--line)}
h1{font-size:24px;margin:0 8px 0 0;letter-spacing:.2px}h1 small{color:var(--mute);font-weight:400;font-size:17px;margin-left:6px}
.seg{display:none;border:1px solid var(--line);border-radius:999px;padding:3px;gap:2px}.seg.on{display:inline-flex}
.seg button{background:none;border:0;color:var(--mute);padding:6px 16px;border-radius:999px;cursor:pointer;font-size:15px;font-weight:600}
.seg button.on{background:var(--text);color:var(--bg)}
.pill{font-size:15px;color:var(--mute);white-space:nowrap}.pill::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--line);margin-right:8px;vertical-align:middle}
.pill:empty{display:none}.pill.ok{color:var(--text)}.pill.ok::before{background:var(--text)}.pill.bad{color:var(--bad)}.pill.bad::before{background:var(--bad)}.pill.warn{color:var(--warn)}.pill.warn::before{background:var(--warn)}
nav{display:flex;gap:6px;margin-left:auto}nav button{background:none;border:1px solid transparent;color:var(--mute);padding:8px 16px;border-radius:10px;cursor:pointer;font-size:16px}
nav button:hover{color:var(--text)}nav button.on{background:var(--panel);border-color:var(--line);color:var(--text)}nav button[hidden]{display:none}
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
.rule{font-weight:700}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:22px}
.card{background:var(--panel);border-radius:14px;padding:22px}.card h3{margin:0 0 14px;font-size:14px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}
.card table{background:none}.card td{padding:10px 0;border-color:var(--line)}.card td+td{text-align:right;font-variant-numeric:tabular-nums}
.mopt{display:block;border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:12px;cursor:pointer}.mopt.on{border-color:var(--text);background:var(--panel2)}
.mopt.off{opacity:.55;cursor:not-allowed}.mopt b{display:block;font-size:18px}.mopt span{color:var(--mute);font-size:15px}.note{color:var(--mute);font-size:14px;margin-top:12px}
.empty{color:var(--mute);padding:28px;background:var(--panel);border-radius:14px}
.rv{font:inherit;font-size:14px;background:none;color:var(--text);border:1px solid var(--line);border-radius:999px;padding:6px 12px;cursor:pointer;margin:2px}
.rv:hover{border-color:var(--text)}.rv-done{font-weight:700}.rv-confirmed{color:var(--text)}.rv-false_alarm{color:var(--warn)}
.big{font-size:56px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}.big small{font-size:18px;color:var(--mute);font-weight:400;margin-left:8px}
.cls{display:grid;grid-template-columns:110px 1fr 64px;align-items:center;gap:12px;margin:10px 0}.cls i{display:block;height:12px;border-radius:6px;background:var(--line)}.cls i b{display:block;height:100%;border-radius:6px}
.cls span:last-child{text-align:right;font-variant-numeric:tabular-nums}
ol.steps{margin:0;padding-left:22px}ol.steps li{margin:0 0 10px}ol.steps li span{color:var(--mute)}
code{background:var(--panel2);border-radius:6px;padding:1px 6px;font-size:14px}
#lb{position:fixed;inset:0;background:#000d;display:none;place-items:center;z-index:9;cursor:zoom-out}#lb img,#lb video{max-width:94vw;max-height:80vh;border-radius:10px;display:block;margin:0 auto}.clipbtn{display:block;margin-top:6px}#lb p{text-align:center;color:var(--text);font-size:16px}
@media(max-width:900px){.cams{grid-template-columns:1fr}nav{margin-left:0;width:100%}header{padding:14px 18px}main{padding:20px 18px}}
</style></head><body>
<header><h1>Prompt2Edge <small id=systitle>site safety</small></h1><div class=seg id=systems></div><span id=health class=pill>connecting…</span><span id=mode class=pill></span><span id=model class=pill></span>
<nav><button data-v=wall class=on>Video wall</button><button data-v=cams>Cameras</button><button data-v=alerts id=nav-alerts>Alerts</button><button data-v=card id=nav-card hidden>Model card</button><button data-v=settings>Settings</button></nav></header>
<main>
<section class="view on" id=v-wall><h2 class=sec>Video wall</h2><img id=wallimg alt="Video wall: every camera with live detections, the latest events and the timeline"></section>
<section class=view id=v-cams>
<h2 class=sec>Overview</h2><div class=kpis><div class=kpi><b id=k-up>–</b><span>cameras online</span></div><div class=kpi><b id=k-al>–</b><span id=k-al-l>alerts since start</span></div>
<div class=kpi><b id=k-ms>–</b><span>model time per frame (median)</span></div><div class=kpi><b id=k-vr>–</b><span id=k-vr-l>false alarms stopped by the second look</span></div><div class=kpi><b id=k-ut>–</b><span>running for</span></div></div>
<h2 class=sec>Cameras</h2><div class=cams id=cams></div></section>
<section class=view id=v-alerts>
<h2 class=sec id=al-h>Alert history</h2><div class=bar><span id=chips></span><select id=camsel><option value="">all cameras</option></select><span style="flex:1"></span><button class=btn id=csv>Download CSV</button></div>
<div class=note id=revstat style="margin:0 0 14px"></div>
<div id=atable></div></section>
<section class=view id=v-card><h2 class=sec>How this model was built and tested</h2><div class=grid2 id=cardbody></div></section>
<section class=view id=v-settings><h2 class=sec>Settings</h2><div class=grid2>
<div class=card><h3>Detection model</h3><div id=mopts></div><button class="btn p" id=apply>Switch model</button><div class=note id=mnote>Switching takes a few seconds and needs no restart. Thresholds change with the model; rules and cameras stay.</div></div>
<div class=card><h3>Thresholds</h3><div id=thr></div><h3 style="margin-top:16px">Rules</h3><div id=rules></div></div>
<div class=card><h3>Cameras</h3><div id=camlist></div><h3 style="margin-top:16px">Mode</h3><div id=modeinfo></div></div>
</div>
<div class=card id=zed style="display:none;margin-top:22px"><h3 id=zed-h>Zone</h3>
<div class=bar><select id=zrule></select><button class=btn id=zundo>Undo point</button><button class=btn id=zclear>Clear</button>
<button class="btn p" id=zsave>Save zone</button><button class=btn id=zdel>Remove zone</button><button class=btn id=zclose>Close</button></div>
<div style="position:relative;max-width:960px"><img id=zimg alt="Camera frame" style="width:100%;display:block;border-radius:10px;background:#000">
<canvas id=zcv style="position:absolute;inset:0;width:100%;height:100%;cursor:crosshair"></canvas></div>
<div class=note id=znote>Click on the image to add corners, at least 3. The point that counts is where a person stands.</div></div>
</section>
</main>
<div id=lb><div><img alt=""><video controls muted playsinline style="display:none"></video><p></p></div></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const SAFETY = {no_helmet:'no hard hat', no_vest:'no vest', person_near_forklift:'near forklift', restricted_area:'restricted area'};
const FIXED = {no_helmet:'#e5484d', no_vest:'#e0a33a', person_near_forklift:'#be96c8', restricted_area:'#8caac8'}, PALETTE = ['#e0a33a','#be96c8','#8caac8','#d6b282'];
const dur = s => { s=Math.floor(s); const h=Math.floor(s/3600), m=Math.floor(s%3600/60); return h? h+'h '+m+'m' : m? m+'m '+(s%60)+'s' : s+'s'; };
const pct = v => v==null ? '–' : (100*v).toFixed(1)+'%';
const cap = s => String(s).charAt(0).toUpperCase() + String(s).slice(1);
let systems = [], sys = new URLSearchParams(location.search).get('system') || '', disp = {title:'Site safety', subject:['person','people'], event:'alert'};
let tz = 'UTC', ruleInfo = {}, view = 'wall', camNames = {}, alertsCache = [], rule = 'all', settings = null, pick = null;
function api(path){ return sys ? path + (path.includes('?') ? '&' : '?') + 'system=' + encodeURIComponent(sys) : path; }
const nice = r => (ruleInfo[r] && ruleInfo[r].label) || SAFETY[r] || String(r).replace(/_/g,' ');
const colour = r => FIXED[r] || (ruleInfo[r] ? PALETTE[ruleInfo[r].i % PALETTE.length] : '#e5484d');
const ev = (n) => n==1 ? disp.event : disp.event+'s';
function local(iso, withDate){ try{ return new Intl.DateTimeFormat('en-GB', Object.assign({timeZone: tz, hour:'2-digit', minute:'2-digit', second:'2-digit', hour12:false, timeZoneName:'short'}, withDate ? {year:'numeric', month:'2-digit', day:'2-digit'} : {})).format(new Date(iso)); }catch(e){ return String(iso).replace('T',' ').slice(0,19)+' UTC'; } }
async function loadSystems(){
  try{ systems = await (await fetch('/systems')).json(); }catch(e){ systems = []; }
  if (!sys && systems.length) sys = systems[0].key;
  const seg = $('systems'); seg.classList.toggle('on', systems.length > 1);
  seg.innerHTML = systems.map(s => '<button data-s="'+esc(s.key)+'"'+(s.key==sys?' class=on':'')+'>'+esc(s.title)+'</button>').join('');
  const me = systems.find(s => s.key==sys) || {};
  disp = {title: me.title || 'Site safety', subject: me.subject || ['person','people'], event: me.event || 'alert'};
  $('systitle').textContent = disp.title.toLowerCase(); document.title = 'Prompt2Edge · ' + disp.title.toLowerCase();
  $('nav-alerts').textContent = cap(ev(2)); $('al-h').textContent = cap(disp.event)+' history'; $('k-al-l').textContent = ev(2)+' since start';
  $('k-vr-l').textContent = me.built ? 'held-out test accuracy (mAP@50)' : 'false alarms stopped by the second look';
  $('nav-card').hidden = !me.built; if (!me.built && view=='card') view = 'wall';
  $('atable').innerHTML = '<div class=empty>No '+ev(2)+' yet. '+(me.built ? 'Each confirmed sighting shows up here with a snapshot.' : 'People without a hard hat or vest show up here with a snapshot.')+'</div>';
}
$('systems').onclick = e => { const b = e.target.closest('button'); if (!b || b.dataset.s==sys) return; switchSystem(b.dataset.s); };
async function switchSystem(k){
  sys = k; history.replaceState(null, '', '?system='+encodeURIComponent(k));
  camNames = {}; alertsCache = []; rule = 'all'; settings = null; pick = null; ruleInfo = {};
  $('cams').innerHTML = ''; $('camsel').innerHTML = '<option value="">all cameras</option>'; $('chips').innerHTML = ''; $('revstat').textContent = '';
  await loadSystems(); show(view); tick(); alerts();
}
function show(v){ view = v; document.querySelectorAll('nav button').forEach(b => b.classList.toggle('on', b.dataset.v==v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id=='v-'+v));
  $('wallimg').src = v=='wall' ? api('/wall.mjpg?fps=2&t=' + Date.now()) : '';
  if (v=='settings') loadSettings(); if (v=='alerts') renderAlerts(); if (v=='card') loadCard(); }
document.querySelector('nav').onclick = e => { if (e.target.dataset.v) show(e.target.dataset.v); };
async function tick(){
  try{
    const s = await (await fetch(api('/status'))).json(), cams = s.cameras, up = cams.filter(c=>c.connected).length;
    (s.rules||[]).forEach((r,i) => ruleInfo[r.name] = {label: r.label, i}); tz = s.timezone || 'UTC';
    $('health').textContent = up+' of '+cams.length+' cameras online'; $('health').className = 'pill '+(up==cams.length?'ok':'bad');
    const me = systems.find(x => x.key==sys) || {};
    $('mode').textContent = me.built ? 'test photos played as camera feeds' : s.shadow ? 'shadow mode · alerts logged, not sent' : 'live · alerts sent';
    $('mode').className = 'pill '+(me.built ? 'ok' : s.shadow?'warn':'ok');
    $('model').textContent = 'model ' + s.model;
    cams.forEach(c => camNames[c.id] = c.name || c.id);
    if (view != 'cams') return;
    $('k-up').textContent = up+' / '+cams.length; $('k-al').textContent = cams.reduce((a,c)=>a+c.alerts,0);
    $('k-ms').textContent = s.inference_ms_p50+' ms'; $('k-ut').textContent = dur(s.uptime_s);
    $('k-vr').textContent = me.built ? pct(me.accuracy && me.accuracy.map50) : s.verifier_rejected+' of '+s.verifier_checked;
    for (const c of cams){
      let el = $('cam-'+c.id);
      if(!el){ el = document.createElement('div'); el.className='cam'; el.id='cam-'+c.id;
        el.innerHTML = '<div class=title><i class=dot></i><b></b></div><div class=vw><img alt=""></div><div class=stats></div>'; $('cams').appendChild(el); }
      el.classList.toggle('down', !c.connected); el.querySelector('.title b').textContent = c.name || c.id;
      if (c.connected) el.querySelector('img').src = api('/cameras/'+encodeURIComponent(c.id)+'/live.jpg?t='+Date.now());
      const now = c.objects_now ?? c.people_now;
      el.querySelector('.stats').innerHTML = '<div><b>'+c.served_fps_10s+'</b>fps checked</div><div><b>'+c.latency_ms_p95+' ms</b>p95 delay</div><div><b>'+now+
        '</b>'+esc(disp.subject[1])+' now</div><div><b>'+c.reconnects+'</b>reconnects</div><div><b>'+c.alerts+'</b>'+esc(ev(2))+'</div>';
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
  const built = (systems.find(x => x.key==sys) || {}).built;
  $('atable').innerHTML = '<table><thead><tr><th>Snapshot</th><th>'+(built?'Seen':'Violation')+'</th><th>Camera</th><th>'+esc(cap(disp.subject[0]))+'</th><th>Time</th><th>Sent</th><th>Review</th></tr></thead><tbody>' +
    rows.map(a => '<tr><td><img loading=lazy src="'+api('/snapshots/'+encodeURIComponent(a.snapshot))+'" data-cap="'+esc(nice(a.rule)+' · '+(camNames[a.camera_id]||a.camera_id)+' · '+local(a.at_utc))+'">'+
      (a.clip ? '<button class=clipbtn data-clip="'+esc(a.clip)+'" data-cap="'+esc(nice(a.rule)+' · '+(camNames[a.camera_id]||a.camera_id)+' · '+local(a.at_utc))+'">Play clip</button>' : '')+'</td>'+
      '<td class=rule style="color:'+colour(a.rule)+'">'+esc(nice(a.rule))+'</td><td>'+esc(camNames[a.camera_id]||a.camera_id)+'</td><td>#'+esc(a.track_id)+'</td><td>'+esc(local(a.at_utc, true))+
      '</td><td>'+(a.shadow?(built?'no (showcase)':'no (shadow mode)'):'yes')+'</td><td>'+reviewCell(a)+'</td></tr>').join('') + '</tbody></table>';
}
function reviewCell(a){
  if (a.review && a.review != 'open') return '<span class="rv-done rv-'+esc(a.review)+'">'+(a.review=='confirmed'?'Confirmed':'False alarm')+'</span> <button class=rv data-id="'+esc(a.alert_id)+'" data-s=open>Undo</button>';
  return '<button class=rv data-id="'+esc(a.alert_id)+'" data-s=confirmed>Confirm</button><button class=rv data-id="'+esc(a.alert_id)+'" data-s=false_alarm>False alarm</button>'; }
async function reviewStats(){ try{ const r = (await (await fetch(api('/reviews'))).json()).overall;
  $('revstat').textContent = r.reviewed ? r.reviewed+' '+ev(r.reviewed)+' reviewed: '+r.confirmed+' confirmed, '+r.false_alarm+' false alarms ('+Math.round(100*r.precision)+'% right)' : 'Mark '+ev(2)+' as confirmed or false alarm to measure accuracy on these cameras.'; }catch(e){} }
$('atable').addEventListener('click', async e => { const b = e.target.closest('.rv'); if (!b) return; e.stopPropagation();
  const r = await fetch(api('/alerts/'+encodeURIComponent(b.dataset.id)+'/review'), {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({review: b.dataset.s})});
  if (r.ok){ const a = alertsCache.find(x => x.alert_id == b.dataset.id); if (a) a.review = b.dataset.s; renderAlerts(); reviewStats(); } });
async function alerts(){ const mine = sys; try{ const got = await (await fetch(api('/alerts?limit=500'))).json(); if (mine != sys) return; alertsCache = got; if (view=='alerts'){ renderAlerts(); reviewStats(); } }catch(e){} }
$('chips').onclick = e => { if (e.target.dataset.r){ rule = e.target.dataset.r; renderAlerts(); } };
$('camsel').onchange = renderAlerts;
$('csv').onclick = () => { const rows = [['time_utc','camera',disp.event,disp.subject[0],'snapshot','clip','sent','review']].concat(filtered().map(a => [a.at_utc, camNames[a.camera_id]||a.camera_id, a.rule, a.track_id, a.snapshot, a.clip||'', a.shadow?'no':'yes', a.review||'open']));
  const blob = new Blob([rows.map(r => r.map(v => '"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\\n')], {type:'text/csv'});
  const u = URL.createObjectURL(blob), l = document.createElement('a'); l.href = u; l.download = 'p2e_'+(sys||'alerts')+'_'+disp.event+'s.csv'; l.click(); URL.revokeObjectURL(u); };
async function loadCard(){
  let c; try{ const r = await fetch(api('/card')); if (!r.ok) return; c = await r.json(); }catch(e){ return; }
  const t = c.test_int8 || c.test || {}, d = c.dataset || {}, sp = d.split || {}, tr = c.train || {}, iss = d.issues || {};
  const per = Object.entries(t.ap50_per_class || {}).map(([k,v],i) => '<div class=cls><span>'+esc(k)+'</span><i><b style="width:'+(100*v).toFixed(1)+'%;background:'+PALETTE[i%PALETTE.length]+'"></b></i><span>'+pct(v)+'</span></div>').join('');
  const boxes = Object.entries(d.boxes_per_class || {}).map(([k,v]) => '<tr><td>'+esc(k)+'</td><td>'+v+' boxes</td></tr>').join('');
  const issues = Object.entries(iss).map(([k,v]) => k.replace(/_/g,' ')+': '+v).join(', ') || 'none found';
  $('cardbody').innerHTML =
    '<div class=card><h3>Accuracy on held-out test photos</h3><div class=big>'+pct(t.map50)+'<small>mAP@50 on '+(sp.test||'?')+' photos</small></div>'+per+
      '<table><tbody><tr><td>mAP@50-95</td><td>'+pct(t.map50_95)+'</td></tr><tr><td>Precision</td><td>'+pct(t.precision)+'</td></tr><tr><td>Recall</td><td>'+pct(t.recall)+'</td></tr>'+
      '<tr><td>Speed on a '+esc(c.hardware||'CPU')+'</td><td>'+esc(c.speed_ms_per_image)+' ms per photo</td></tr><tr><td>Model size</td><td>'+esc(c.model_mb ?? '–')+' MB (INT8)</td></tr></tbody></table>'+
      '<div class=note>Scores of the deployed INT8 model on photos it never saw in training. Accuracy on a live camera needs a trial.</div></div>'+
    '<div class=card><h3>Data</h3><table><tbody><tr><td>Photos kept</td><td>'+(d.images_kept||'–')+'</td></tr><tr><td>Train / validation / test</td><td>'+[sp.train,sp.val,sp.test].join(' / ')+'</td></tr>'+
      boxes+'<tr><td>Checks</td><td>'+esc(issues)+'</td></tr></tbody></table><div class=note>No test photo has a near copy in training (checked with image hashes before training).</div></div>'+
    '<div class=card><h3>How it was built</h3><ol class=steps>'+
      '<li>Checked and imported the dataset <span>('+esc(d.format||'')+' format, '+(d.images_kept||'?')+' photos)</span></li>'+
      '<li>Used the split that came with the dataset and checked it for near copies <span>('+[sp.train,sp.val,sp.test].join(' / ')+')</span></li>'+
      '<li>Trained from a small pretrained detector <span>('+esc(tr.epochs)+' epochs at '+esc(tr.imgsz)+' px on '+esc(tr.device||'cpu')+', '+Math.round((tr.train_seconds||0)/60)+' min)</span></li>'+
      '<li>Exported to OpenVINO INT8 and scored again on the test photos <span>('+pct(t.map50)+' mAP@50)</span></li>'+
      '<li>Registered as <code>'+esc(c.name)+'@'+esc(c.version)+'</code> and started here with its own rules</li></ol>'+
      '<div class=note>One command: <code>p2e build &lt;dataset&gt; --name '+esc(c.name)+'</code>. Whole build '+esc(c.total_minutes)+' min on a 4-core CPU, no GPU.</div></div>';
}
async function loadSettings(){
  try{ settings = await (await fetch(api('/settings'))).json(); }catch(e){ return; }
  pick = pick || settings.model;
  $('mopts').innerHTML = settings.models.map(m => '<label class="mopt'+(m.key==pick?' on':'')+(m.compatible?'':' off')+'" data-m="'+esc(m.key)+'"><b>'+esc(m.title)+
    (m.key==settings.model?' · running':'')+'</b><span>'+esc(m.desc)+(m.compatible?'':'. Different classes: start it from a site config')+'</span></label>').join('');
  $('thr').innerHTML = '<table><tbody>'+Object.entries(settings.thresholds).map(([k,v]) => '<tr><td>'+esc(k)+'</td><td>'+Number(v).toFixed(2)+'</td></tr>').join('')+'</tbody></table>';
  $('rules').innerHTML = '<table><tbody>'+settings.rules.map(r => '<tr><td class=rule style="color:'+colour(r.name)+'">'+esc(nice(r.name))+'</td><td>'+esc(Object.entries(r.params).filter(([k])=>k!='polygon'&&k!='label').map(([k,v])=>k+' '+v).join(', '))+'</td></tr>').join('')+'</tbody></table>';
  $('camlist').innerHTML = '<table><tbody>'+settings.cameras.map(c => '<tr><td>'+esc(c.name)+'</td><td>'+esc(Array.isArray(c.rules)?c.rules.map(nice).join(', '):'all rules')+
    (Object.keys(c.zones||{}).length ? '<br><small>zones: '+esc(Object.keys(c.zones).map(nice).join(', '))+'</small>' : '')+
    '</td><td>'+(c.zone_rules && c.zone_rules.length ? '<button class=rv data-z="'+esc(c.id)+'">Zones</button>' : '')+'</td></tr>').join('')+'</tbody></table>';
  $('modeinfo').innerHTML = '<table><tbody><tr><td>'+esc(cap(ev(2)))+'</td><td>'+(settings.shadow?'logged, not sent':'live: sent to the webhook')+'</td></tr><tr><td>Second look</td><td>'+(settings.verify?'on':'off')+
    '</td></tr><tr><td>Motion gate</td><td>'+(settings.motion?'on':'off')+'</td></tr><tr><td>Analysis rate</td><td>'+settings.analysis_fps+' fps per camera</td></tr></tbody></table>';
}
// Zone editor: click corners on the camera frame, save per rule. Points are shares of the frame (0 to 1).
let zcam = null, zpts = [];
function zdraw(){
  const cv = $('zcv'), img = $('zimg'); if (!img.naturalWidth) return;
  cv.width = img.clientWidth; cv.height = img.clientHeight; const g = cv.getContext('2d'), W = cv.width, H = cv.height;
  const c = settings.cameras.find(x => x.id==zcam), sel = $('zrule').value;
  Object.entries(c.zones||{}).forEach(([r, poly]) => { if (r==sel) return; g.strokeStyle = '#d6b282'; g.lineWidth = 2; g.beginPath();
    poly.forEach(([x,y],i) => i ? g.lineTo(x*W,y*H) : g.moveTo(x*W,y*H)); g.closePath(); g.stroke(); });
  if (!zpts.length) return;
  g.fillStyle = 'rgba(229,72,77,.22)'; g.strokeStyle = '#e5484d'; g.lineWidth = 3; g.beginPath();
  zpts.forEach(([x,y],i) => i ? g.lineTo(x*W,y*H) : g.moveTo(x*W,y*H)); if (zpts.length > 2){ g.closePath(); g.fill(); } g.stroke();
  zpts.forEach(([x,y]) => { g.fillStyle = '#f2ead8'; g.beginPath(); g.arc(x*W, y*H, 5, 0, 7); g.fill(); });
}
function zopen(id){
  zcam = id; const c = settings.cameras.find(x => x.id==id);
  $('zed').style.display = 'block'; $('zed-h').textContent = 'Zones · ' + c.name;
  $('zrule').innerHTML = c.zone_rules.map(r => '<option value="'+esc(r.name)+'">'+esc(nice(r.name))+(r.kind=='zone_presence'?' (alert inside)':' (limit to inside)')+'</option>').join('');
  zpts = (c.zones||{})[$('zrule').value] ? c.zones[$('zrule').value].map(p => p.slice()) : [];
  ['zundo','zclear','zsave','zdel'].forEach(b => $(b).disabled = settings.readonly);
  $('znote').textContent = settings.readonly ? 'Settings are read-only on this server (P2E_READONLY).' : 'Click on the image to add corners, at least 3. The point that counts is where a person stands.';
  $('zimg').onload = zdraw; $('zimg').src = api('/cameras/'+encodeURIComponent(id)+'/frame.jpg?t='+Date.now());
  $('zed').scrollIntoView({behavior:'smooth'});
}
$('camlist').onclick = e => { const b = e.target.closest('[data-z]'); if (b) zopen(b.dataset.z); };
$('zrule').onchange = () => { const c = settings.cameras.find(x => x.id==zcam), z = (c.zones||{})[$('zrule').value]; zpts = z ? z.map(p => p.slice()) : []; zdraw(); };
$('zcv').onclick = e => { if (settings.readonly) return; const r = e.target.getBoundingClientRect();
  zpts.push([+Math.min(1, Math.max(0, (e.clientX-r.left)/r.width)).toFixed(4), +Math.min(1, Math.max(0, (e.clientY-r.top)/r.height)).toFixed(4)]); zdraw(); };
$('zundo').onclick = () => { zpts.pop(); zdraw(); }; $('zclear').onclick = () => { zpts = []; zdraw(); };
$('zclose').onclick = () => { $('zed').style.display = 'none'; zcam = null; };
window.addEventListener('resize', () => zcam && zdraw());
async function zsend(method, body){
  const rule = $('zrule').value;
  try{ const r = await fetch(api('/cameras/'+encodeURIComponent(zcam)+'/zones/'+encodeURIComponent(rule)), {method, headers:{'Content-Type':'application/json'}, body: body && JSON.stringify(body)});
    const j = await r.json(); $('znote').textContent = r.ok ? (method=='DELETE' ? 'Zone removed.' : 'Zone saved. It works from the next frame.') : 'Not saved: '+(j.detail||r.status);
    if (r.ok){ const id = zcam; await loadSettings(); zcam = id; if (method=='DELETE') zpts = []; zdraw(); } }catch(e){ $('znote').textContent = 'Not saved: service unreachable.'; }
}
$('zsave').onclick = () => { if (zpts.length < 3){ $('znote').textContent = 'A zone needs at least 3 corners.'; return; } zsend('PUT', {polygon: zpts}); };
$('zdel').onclick = () => zsend('DELETE');
$('mopts').onclick = e => { const l = e.target.closest('.mopt'); if (l && !l.classList.contains('off')){ pick = l.dataset.m; loadSettings(); } };
$('apply').onclick = async () => { if (!pick || !settings || pick==settings.model) return; $('mnote').textContent = 'Switching…';
  try{ const r = await fetch(api('/settings/model'), {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({choice: pick})});
    const j = await r.json(); $('mnote').textContent = r.ok ? 'Now running '+j.model+'.' : 'Not switched: '+(j.detail||r.status); }catch(e){ $('mnote').textContent = 'Not switched: service unreachable.'; }
  loadSettings(); };
function lbShow(cap, img, clip){ const im = $('lb').querySelector('img'), v = $('lb').querySelector('video');
  im.style.display = img ? '' : 'none'; if (img) im.src = img;
  v.style.display = clip ? '' : 'none'; v.pause(); if (clip){ v.src = clip; v.play().catch(()=>{}); } else v.removeAttribute('src');
  $('lb').querySelector('p').textContent = cap; $('lb').style.display='grid'; }
$('atable').onclick = e => { const b = e.target.closest('.clipbtn');
  if (b) lbShow(b.dataset.cap + ' · from 5 s before to 5 s after', null, api('/clips/'+encodeURIComponent(b.dataset.clip)));
  else if (e.target.tagName=='IMG') lbShow(e.target.dataset.cap, e.target.src, null); };
$('lb').querySelector('video').onerror = e => { if ($('lb').style.display=='grid' && e.target.getAttribute('src')) $('lb').querySelector('p').textContent = 'The clip is still being saved (it ends 5 s after the alert). Try again in a few seconds.'; };
const lbHide = () => { $('lb').style.display='none'; $('lb').querySelector('video').pause(); };
$('lb').onclick = e => { if (e.target.tagName != 'VIDEO') lbHide(); }; document.onkeydown = e => { if (e.key=='Escape') lbHide(); };
loadSystems().then(() => { show('wall'); tick(); alerts(); setInterval(tick, 1000); setInterval(alerts, 3000); });
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    get_engine()
    return DASHBOARD
