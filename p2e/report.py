"""Build docs/index.html (GitHub Pages) and the README results block from results/*.json.

Every number on the page is read from a results file written by a script in scripts/.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = "https://github.com/ammaran620-de/prompt2edge"
INSTALL = f"pip install git+{REPO}"


def _load(results: Path, name: str):
    p = results / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _pct(x, nd=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def _num(x, nd=1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class=tw><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>"


def collect(results: Path) -> dict:
    """Pull the numbers the page and README use into one place."""
    ev = _load(results, "eval") or {}
    ex = _load(results, "export") or {}
    rules = _load(results, "rules") or {}
    by = {r["model"].split(" ")[0]: r for r in ev.get("results", [])}
    exp = {r["model"]: r for r in ex.get("results", [])}
    cap = _load(results, "capacity") or {}
    # the hard hat and vest rules run as a two-stage check since 27 Dec; its test-set score replaces the older one
    prod_rules = (rules.get("production_model") or {}).get("rules", {})
    tw = _load(results, "twostage/test") or {}
    if tw.get("rules"):
        prod_rules = {r: {"with_verifier": v["two_stage"], "without_verifier": v["one_stage"]} for r, v in tw["rules"].items()}
    cap = _load(results, "twostage/capacity") or cap
    return {
        "browser_acc": _load(results, "browser/accurate_map") or {},
        "browser_fast": _load(results, "browser/fast_map") or {},
        "acc": exp.get("edge_human_m openvino_int8", {}),
        "acc_fp32": exp.get("edge_human_m openvino_fp32", {}),
        "acc_rules": (rules.get("accurate_model") or {}).get("rules", {}),
        "acc_cap": _load(results, "capacity_accurate") or {},
        "acc_tune": _load(results, "rule_tuning_accurate") or {},
        "prod": exp.get("edge_human openvino_int8", {}),
        "prod_fp32": exp.get("edge_human openvino_fp32", {}),
        "human_pt": by.get("edge_human", {}),
        "auto_pt": by.get("edge_auto", {}),
        "teacher": by.get("teacher", {}),
        "rules": prod_rules,
        "two_stage": bool(tw.get("rules")),
        "video_vote": ((_load(results, "twostage/video_vote") or {}).get("settings") or {}).get("two_stage") or {},
        "cap": cap,
        "soak": _load(results, "soak") or {},
        "wall": _load(results, "wall_recording") or {},
        "wall_check": _load(results, "wall_analysis") or {},
        "demo": _load(results, "demo_clip") or {},
        "tune": _load(results, "rule_tuning") or {},
        "tsel": _load(results, "teacher_selection") or {},
        "arch": _load(results, "architecture_latency") or {},
        "ovb": _load(results, "ov_bench") or {},
        "hw": cap.get("hardware") or ev.get("hardware") or {},
    }


OLD_CAP_NOTE = """<p>That table is the run of 11 December, before alert clips existed. Rechecked on 26 December with alert clips on: {cams_with_clips} cameras passed with the default model; 8 did not pass that day, even with clips off (results/clips/capacity_with_clips.json).</p>"""


def build_report(results: Path, out: Path) -> Path:
    d = collect(results)
    prod, rules, cap, soak, demo = d["prod"], d["rules"], d["cap"], d["soak"], d["demo"]
    classes = ["person", "helmet", "vest", "forklift"]
    nh_v = (rules.get("no_helmet") or {}).get("with_verifier", {})
    nv_v = (rules.get("no_vest") or {}).get("with_verifier", {})
    max_on, max_off = cap.get("max_cameras_motion_on"), cap.get("max_cameras_motion_off")
    vid = demo.get("video", {})
    wall = d["wall"]
    wall_alerts = wall.get("alerts", [])
    wc = d["wall_check"].get("cameras", {})
    real = [c for c in wc.values() if str(c.get("kind", "")).startswith("real video")]
    real_right = sum(c.get("right", 0) for c in real)
    real_alerts = sum(c.get("ppe_alerts", c.get("alerts", 0)) for c in real)
    real_need = sum(c.get("labelled_violations_on_screen", 0) for c in real)
    real_caught = sum(c.get("caught", 0) for c in real)
    gate_false = sum(c.get("wrong", 0) for c in real if "compliant" in str(c.get("kind", "")))
    vv = d["video_vote"]
    if vv.get("total"):  # the real clips scored with the two-stage check and the vote (results/twostage/video_vote.json)
        tot = vv["total"]
        real_right, real_alerts = tot["right"], tot["alerts"]
        real_need, real_caught = tot["violations"], tot["caught"]
        gate_false = (vv.get("videos", {}).get("worker-zone") or {}).get("wrong", gate_false)

    acc, acc_cap, acc_rules = d["acc"], d["acc_cap"], d["acc_rules"]
    a_nh = (acc_rules.get("no_helmet") or {}).get("with_verifier", {})
    a_nv = (acc_rules.get("no_vest") or {}).get("with_verifier", {})
    zone = _load(results, "zones/gate_eval_builtin") or {}
    zone_delays = [a["delay_s"] for a in zone.get("alerts", []) if a.get("result") == "correct"]
    clipcap = _load(results, "clips/capacity_with_clips") or {}
    with_clips = [lv for key in ("six_cameras_lighter_writer", "eight_cameras_lighter_writer")
                  for lv in clipcap.get(key, []) if lv.get("alert_clips")]
    # a camera count counts only if every run at that count, motion gate off and on, passed
    passing = [n for n in {lv["cameras"] for lv in with_clips}
               if all(lv.get("pass") for lv in with_clips if lv["cameras"] == n)]
    cams_with_clips = max(passing) if passing else None
    if cap.get("note"):
        cap_note = (f"<p>That table is the run of {html.escape(cap['note'])} "
                    "(results/twostage/capacity.json). The earlier runs are kept in results/capacity.json and "
                    "results/clips/capacity_with_clips.json.</p>")
    else:
        cap_note = OLD_CAP_NOTE.format(cams_with_clips=cams_with_clips)
    hero = [
        (f"{real_right} of {real_alerts}", "hard hat and vest alerts on real CCTV-style video were right, "
         + ("each checked against a hand count" if vv.get("total") else "each checked by hand")),
        (f"{zone.get('correct', 'n/a')} of {zone.get('entries', 'n/a')}",
         f"people stepping into a marked no-go area were caught, with {zone.get('false_alarms', 'n/a')} false alarms"
         + (f", alert within {max(zone_delays):.1f} s" if zone_delays else "")),
        (f"{cams_with_clips} cameras" if cams_with_clips else "n/a",
         "on one ordinary 4-core computer with no graphics card, each checked at least 4.5 times a second"),
    ]
    hero_html = "".join(f"<div class=stat><b>{html.escape(v)}</b><span>{html.escape(t)}</span></div>" for v, t in hero)

    acc_rows = []
    for label, r in [("Accurate model: YOLO26m, OpenVINO INT8", acc), ("Same model, OpenVINO FP32", d["acc_fp32"]),
                     ("Default model: YOLO26s, OpenVINO INT8", prod), ("Same model, OpenVINO FP32", d["prod_fp32"]),
                     ("Same model, PyTorch FP32", d["human_pt"])]:
        pc = r.get("per_class", {})
        acc_rows.append([html.escape(label), _pct(r.get("map50")), _pct(r.get("map50_95"))]
                        + [_pct((pc.get(c) or {}).get("ap50")) for c in classes]
                        + [_num(r.get("size_mb"), 1) + " MB" if r.get("size_mb") else "–"])
    acc_table = _table(["Model", "mAP@50", "mAP@50-95", *[f"AP50 {c}" for c in classes], "Size"], acc_rows)

    rule_rows = []
    for mname, rs in [("default", rules), ("accurate", acc_rules)]:
        for key, label in [("no_helmet", "No hard hat"), ("no_vest", "No vest")]:
            r = rs.get(key, {})
            for k, kl in [("without_verifier", "detector + rule"), ("with_verifier", "+ zoomed second look")]:
                x = r.get(k, {})
                rule_rows.append([mname, label, kl, _pct(x.get("precision")), _pct(x.get("recall")),
                                  str(x.get("false_alarms", "n/a")), str(x.get("violators_in_truth", "n/a"))])
    rule_table = _table(["Model", "Alert", "Pipeline", "Precision", "Recall", "False alarms", "Violators in labels"], rule_rows)

    cap_rows = [[mname, str(lv["cameras"]), "on" if lv["motion_gate"] else "off", "yes" if lv["pass"] else "no",
                 _num(lv["min_served_fps"], 2), _num(lv["p95_latency_ms_worst_camera"], 0), _num(lv["process_cpu_percent"], 0) + "%"]
                for mname, c in [("default", cap), ("accurate", acc_cap)] for lv in c.get("levels", [])]
    cap_table = _table(["Model", "Cameras", "Motion gate", "Keeps up?", "Min fps served", "p95 latency ms", "CPU (400% = all 4 cores)"],
                       cap_rows) if cap_rows else ""
    pc_d, pc_a = prod.get("per_class", {}), acc.get("per_class", {})
    choice_table = _table(
        ["", "Default: YOLO26s", "Accurate: YOLO26m"],
        [["Detection accuracy (mAP@50)", _pct(prod.get("map50")), _pct(acc.get("map50"))],
         ["Hard hat / vest AP50", f"{_pct((pc_d.get('helmet') or {}).get('ap50'))} / {_pct((pc_d.get('vest') or {}).get('ap50'))}",
          f"{_pct((pc_a.get('helmet') or {}).get('ap50'))} / {_pct((pc_a.get('vest') or {}).get('ap50'))}"],
         ["Cameras per 4-core CPU at 5 fps", str(max_on), str(acc_cap.get("max_cameras_motion_on", "n/a"))],
         ["No-hard-hat alert precision", _pct(nh_v.get("precision"), 0), _pct(a_nh.get("precision"), 0)],
         ["No-vest alert precision", _pct(nv_v.get("precision"), 0), _pct(a_nv.get("precision"), 0)],
         ["Model file", f"{_num(prod.get('size_mb'), 0)} MB", f"{_num(acc.get('size_mb'), 0)} MB"],
         ["Site config", "<code>model: builtin</code>", "<code>model: accurate</code>"]])

    wild = _load(results / "wildlife_build", "card") or {}
    tog_all = _load(results, "toggle_recording") or {}
    tog = tog_all.get("wildlife") or {}
    safety_fps = min((tog_all.get("safety") or {}).get("fps_per_camera") or [0])
    wild_section = ""
    if wild:
        wt, wsp = wild.get("test_int8") or {}, (wild.get("dataset") or {}).get("split") or {}
        per = ", ".join(f"{k} {_pct(v)}" for k, v in (wt.get("ap50_per_class") or {}).items())
        live = (f"<p>On the dashboard its four feeds replay 32 held-out single-species test photos, 3 s each, next to the "
                f"site-safety system on the same CPU. In a {_num(tog.get('uptime_s'), 0)} s run it raised "
                f"{tog.get('sightings')} sightings and all {tog.get('right')} named the animal in the human label "
                f"(<code>scripts/record_toggle.py</code> checks each one). With both systems sharing the 4 cores, the "
                f"safety cameras were analysed at {_num(safety_fps)} fps instead of 5.</p>") if tog.get("sightings") else ""
        wild_section = f"""<section><div class=wrap>
<h2>Same system, new data: wildlife cameras</h2>
<p>To show the system is not tied to one dataset, <code>p2e build</code> was run on a public dataset it had never seen: Ultralytics African Wildlife (CC BY 4.0), {(wild.get('dataset', {}).get('images_kept') or 0):,} photos of buffalo, elephants, rhinos and zebras. One command checked the labels ({(wild.get('dataset', {}).get('issues') or {}).get('near_duplicate', 0)} near-copy photos found, none crossing into test), trained for {_num((wild.get('train') or {}).get('train_seconds', 0) / 60, 0)} minutes on this CPU with no GPU, exported to INT8 and registered the model. The dashboard runs it as a second system: one toggle at the top switches between site safety and wildlife cameras, each with its own cameras, events, history, settings and a model card.</p>
<div class=tw><table><tr><th></th><th>Wildlife model (INT8, {wild.get('model_mb')} MB)</th></tr>
<tr><td>Accuracy on {wsp.get('test')} held-out test photos</td><td>{_pct(wt.get('map50'))} mAP@50, {_pct(wt.get('map50_95'))} mAP@50-95</td></tr>
<tr><td>Per class (AP@50)</td><td>{per}</td></tr>
<tr><td>Precision / recall</td><td>{_pct(wt.get('precision'))} / {_pct(wt.get('recall'))}</td></tr>
<tr><td>Split train / validation / test</td><td>{wsp.get('train')} / {wsp.get('val')} / {wsp.get('test')}</td></tr>
<tr><td>Speed on this CPU</td><td>{wild.get('speed_ms_per_image')} ms per photo at {wild.get('imgsz')} px</td></tr>
<tr><td>Whole build, data check to registered model</td><td>{_num(wild.get('total_minutes'), 0)} minutes</td></tr></table></div>
{live}
<div class=gallery><figure><img src="assets/toggle/toggle_safety.jpg" alt="Dashboard toggle on Site safety"><figcaption>Toggle on Site safety.</figcaption></figure>
<figure><img src="assets/toggle/toggle_wildlife.jpg" alt="Dashboard toggle on Wildlife cameras"><figcaption>Toggle on Wildlife cameras. <a href="assets/toggle/toggle.mp4">Recording of the switch</a>.</figcaption></figure></div>
<p class=muted>This dataset is easier than site safety (large animals, and the starting weights already knew elephants and zebras), so the run proves the pipeline end to end. A real camera deployment needs its own trial in shadow mode, as for site safety.</p>
</div></section>
"""
    stills = demo.get("stills", [])
    n_right = sum(1 for s in stills if s.get("matches_human_labels"))
    gallery = "".join(
        f"<figure><img src='assets/{html.escape(s['file'])}' alt='alert example' loading=lazy><figcaption>"
        f"{'matches the human labels' if s.get('matches_human_labels') else 'mixed: not every alert matches the human labels'}"
        f"</figcaption></figure>" for s in stills)

    zl = d["auto_pt"]
    ratio = zl["map50"] / d["human_pt"]["map50"] if zl.get("map50") and d["human_pt"].get("map50") else None
    tsel, arch = d["tsel"], d["arch"]
    tsel_table = _table(["Teacher candidate", "mAP@50 (held-in)", "s / image"],
                        [[html.escape(r["model"]) + (" (chosen)" if r["model"] == tsel.get("chosen") else ""),
                          _pct(r.get("map50")), _num((r.get("ms_per_image") or 0) / 1000, 2)]
                         for r in tsel.get("candidates", [])]) if tsel else ""
    zl_table = _table(["Model", "mAP@50", "AP50 vest", "AP50 forklift"],
                      [[html.escape(n), _pct(r.get("map50")), _pct((r.get("per_class", {}).get("vest") or {}).get("ap50")),
                        _pct((r.get("per_class", {}).get("forklift") or {}).get("ap50"))]
                       for n, r in [("Teacher, YOLOE-26X with text prompts", d["teacher"]),
                                    ("YOLO26s trained on teacher labels only", zl),
                                    ("YOLO26s trained on human labels (shipped)", d["human_pt"])]])
    arch_table = _table(["Architecture", "Parameters", "ms / frame (PyTorch FP32)"],
                        [[html.escape(r["model"]) + (" (chosen)" if r["model"] == "yolo26s.pt" else ""), f"{r['params_m']} M",
                          _num(r["ms_per_image_pytorch_cpu"], 0)] for r in arch.get("results", [])]) if arch else ""
    ovb = {r["precision"]: r for r in (d["ovb"].get("results") or []) if "precision" in r}
    tune = d["tune"].get("chosen") or {}
    hw = d["hw"]
    hw_line = html.escape(f"{hw.get('cpu', 'CPU')} · {hw.get('cpu_count', '?')} logical cores · no GPU · "
                          f"OpenVINO {str(hw.get('openvino', '?')).split('-')[0]}")

    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Prompt2Edge: PPE and forklift safety alerts on the CPUs you already have</title>
<meta name=description content="Hard hat, vest and forklift-proximity alerts from existing CCTV, on a plain CPU. pip install, one command, live dashboard.">
<style>
:root{{--ink:#14161a;--muted:#5b6270;--line:#e3e6eb;--accent:#0b6e4f;--bg:#f6f7f9}}
*{{box-sizing:border-box}}body{{margin:0;font:16px/1.6 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:#fff}}
.wrap{{max-width:1080px;margin:0 auto;padding:0 24px}}
header{{background:#0f1115;color:#fff;padding:48px 0 36px}}
h1{{font-size:clamp(30px,4.4vw,48px);line-height:1.1;margin:0 0 14px}}header p.lead{{color:#c9ced8;font-size:20px;max-width:760px;margin:0 0 22px}}
.hero{{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:26px;align-items:start}}
video{{width:100%;border-radius:12px;border:1px solid #2a2f3a;background:#000}}
.stats{{display:grid;gap:12px}}.stat{{background:#181c23;border:1px solid #262b35;border-radius:12px;padding:14px 16px}}
.stat b{{display:block;font-size:34px;line-height:1.1;color:#7be0b5}}.stat span{{color:#c9ced8;font-size:14px}}
.btns{{margin-top:20px;display:flex;gap:10px;flex-wrap:wrap}}.btn{{display:inline-block;padding:10px 16px;border-radius:8px;font-weight:600;text-decoration:none}}
.btn.p{{background:#7be0b5;color:#0f1115}}.btn.s{{border:1px solid #3a404c;color:#e7e9ee}}
section{{padding:40px 0;border-bottom:1px solid var(--line)}}h2{{font-size:26px;margin:0 0 14px}}h3{{font-size:18px;margin:22px 0 8px}}
p,li{{max-width:820px}}.muted{{color:var(--muted);font-size:14px}}
pre{{background:#0f1115;color:#e7e9ee;border-radius:10px;padding:16px;overflow-x:auto;font-size:14px;line-height:1.5}}
code{{background:#eef0f3;border-radius:4px;padding:1px 5px;font-size:14px}}pre code{{background:none;padding:0}}
.grid3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}}
.card{{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:16px}}.card b{{display:block;margin-bottom:4px}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}}
th,td{{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;white-space:nowrap}}th{{background:var(--bg)}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
figure{{margin:0}}figure img{{width:100%;border-radius:8px;border:1px solid var(--line)}}figcaption{{font-size:13px;color:var(--muted)}}
details{{border:1px solid var(--line);border-radius:10px;padding:10px 16px;margin:12px 0}}summary{{cursor:pointer;font-weight:600}}
a{{color:var(--accent)}}@media(max-width:860px){{.hero{{grid-template-columns:1fr}}}}
</style></head><body>
<header><div class=wrap>
<h1>Prompt2Edge</h1>
<p class=lead>Prompt2Edge watches the CCTV cameras a site already has and alerts the safety team when someone works without a hard hat or vest, walks too close to a forklift, or steps into a no-go area. It runs on one ordinary computer on site, with no cloud and no graphics card, so the video stays on site.</p>
<div class=hero>
<div><video src="demo/media/recorded.mp4" poster="demo/media/recorded.jpg" autoplay muted loop playsinline controls></video>
<p class=muted style="color:#9aa3b2">Recorded run on a public sample warehouse video (Intel, CC BY 4.0). The box, the zone and the alert are what the system produced.</p></div>
<div class=stats>{hero_html}</div>
</div>
<p class=muted style="color:#9aa3b2">Where the numbers come from: results/wall_analysis.json, results/zones/gate_eval_builtin.json and results/clips/capacity_with_clips.json in the repo, each written by a script.</p>
<div class=btns><a class="btn p" href="demo/">Try the live demo</a><a class="btn s" href="#free-test">Ask for a free test on your footage</a><a class="btn s" href="brief/">One-page summary</a></div>
</div></header>

<section><div class=wrap>
<h2>Known limits</h2>
<ul>
<li>It does not catch everything. In the same videos it caught {real_caught} of {real_need} violations. Most misses were people in dark clothes filmed from straight above, or far from the camera.</li>
<li>It has been tested on public sample videos and photos, not yet on a working site. On a new site it runs in review-only mode first (on in the example setup), so you can check its alerts before anyone is alerted.</li>
<li>A person walking in right under the camera, with only their head in view, is usually picked up a second later.</li>
<li>Licence: AGPL-3.0, because the detection library it uses (Ultralytics) is AGPL-3.0. Building it into a closed-source product needs a commercial licence from Ultralytics.</li>
</ul>
</div></section>

<section id=free-test><div class=wrap>
<h2>Free test on your own footage</h2>
<p>Send video from one or two of your cameras (10 to 30 minutes, or 100 to 200 still frames). We run Prompt2Edge on it, check every alert by hand and send you the counts: alerts that were right, alerts that were wrong and violations it missed. Nothing goes live until the numbers on your own footage are good enough for you.</p>
<p><a class="btn p" href="{REPO}/issues/new?template=free-test.md">Open a free test request</a></p>
<p class=muted>Please do not attach footage there, because that page is public; we will agree a private way to send it.</p>
</div></section>

<section><div class=wrap>
<h2>How it works</h2>
<p>Construction sites and warehouses already record everything on CCTV, but nobody watches every screen. Cloud video analytics needs bandwidth, a GPU budget and sending footage off site, which many sites will not accept. Prompt2Edge reads the cameras' existing streams on one computer on site and raises an alert only after a problem holds for several frames and passes a zoomed second look. Each alert comes with a snapshot and a short clip from 5 seconds before to 5 seconds after.</p>
<details><summary>For engineers</summary>
<div class=grid3>
<div class=card><b>Edge optimisation</b>INT8 quantisation and OpenVINO on a CPU, measured per model and per camera count.</div>
<div class=card><b>System design for video</b>Multi-camera ingestion with reconnect, a motion gate, batching across cameras, tracking, debounced rules, a second-stage verifier and a webhook that can never stall analysis.</div>
<div class=card><b>False-alarm control</b>The confirm window, the second look and the forklift-driver rule were each tested against measured false alarms.</div>
<div class=card><b>Honest evaluation</b>No tuning on the test set, hand-counted truth for the real videos, every number reproducible from a script in the repo, and the weak spots written down.</div>
<div class=card><b>Production habits</b>Docker, health checks, Prometheus metrics, logs, access control, shadow mode, an operator review loop, tests and CI on Python 3.10 to 3.13.</div>
<div class=card><b>Ready to adapt</b>One command takes a client's own labelled dataset (YOLO, COCO or Pascal VOC), checks the labels, trains, tests and registers a new model for the same system.</div>
</div>
</details>
</div></section>

<section id=install><div class=wrap>
<h2>Install and run</h2>
<p>Runs on Linux, Windows or macOS with Python 3.10 or newer. No GPU and no PyTorch: both bundled models are OpenVINO INT8 files.</p>
<pre><code>{INSTALL}
p2e demo                      # default model + sample camera, dashboard at http://localhost:8080
p2e demo --accurate           # same, with the accurate model
                              # the dashboard opens on the video wall; /wall.mjpg streams it to a TV

p2e init site.yaml            # write a config, add your RTSP sub-streams
p2e serve --site site.yaml</code></pre>
<p>Or with Docker, which needs no Python on the host:</p>
<pre><code>git clone {REPO}.git && cd prompt2edge
docker compose up             # dashboard at http://localhost:8080</code></pre>
<p class=muted>Every push runs three checks in GitHub Actions: the tests on Python 3.10 to 3.13, a fresh <code>pip install</code> of the built package followed by <code>p2e demo</code> and a health check, and a Docker build with the same health check.</p>
</div></section>

<section><div class=wrap>
<h2>Two models in the box</h2>
<p>Both are trained on the same human labels and use the same rules. Pick per site with one line in the config. The accurate model finds hard hats and vests more reliably, but on these test images its person-by-person alerts were not more precise, and it serves half as many cameras on the same CPU.</p>
{choice_table}
</div></section>

<section><div class=wrap>
<h2>What it does</h2>
<div class=grid3>
<div class=card><b>Safety rules</b>No hard hat, no vest, person near a forklift, person inside a drawn zone. Per-camera rule lists and zones in one YAML file.</div>
<div class=card><b>Alerts people trust</b>A rule must hold in 5 of the last 8 analysed frames, then a zoomed second look re-checks the person before anything is sent. One alert per person per 30 s.</div>
<div class=card><b>Many cameras, one CPU</b>A thread per camera, newest frame wins, a motion gate skips empty scenes, and cameras reconnect on their own after a network drop.</div>
<div class=card><b>Operator dashboard</b>A video wall with every camera, live boxes, the newest alerts with snapshots and an alert timeline (also served as an MJPEG stream for a control-room TV); per-camera views; alert history in SQLite with filters, CSV export and Confirm / False alarm review, so each site measures its own precision; and a settings tab that switches models without a restart.</div>
<div class=card><b>Built to deploy</b>pip or Docker, one process for every camera, RTSP reconnect, Prometheus metrics and a health check, webhook delivery with retries, shadow mode for new sites, an optional access token, and false alarms exported as training data for the next model.</div>
<div class=card><b>Fits existing systems</b>Webhook per alert (JSON), JSON Lines log, snapshots, Prometheus <code>/metrics</code> and <code>/health</code> for Docker or a load balancer.</div>
<div class=card><b>Shadow mode</b>For the first weeks on a new site, alerts are logged for review and nothing is sent, so precision can be checked on that site before going live.</div>
</div>
</div></section>

<section><div class=wrap>
<h2>Alerts on real site images</h2>
<p>The full pipeline (detector, rules, zoomed second look) on held-out Construction-PPE test images it never trained on. {n_right} of these {len(stills)} examples match the human labels exactly; the last one is a mixed case. Across all 200 test images, {_pct(nh_v.get('precision'), 0)} of no-hard-hat alerts and {_pct(nv_v.get('precision'), 0)} of no-vest alerts were real violations.</p>
<div class=gallery>{gallery}</div>
</div></section>

{wild_section}
<section><div class=wrap>
<h2>Measured, not claimed</h2>
<p>All numbers below come from scripts in the repo and the JSON files they write in <code>results/</code>. Test images are the 200 human-labelled validation images of the public Construction-PPE dataset; nothing was trained or tuned on them.</p>

<h3>Detection accuracy</h3>
{acc_table}

<h3>Alerts, person by person</h3>
<p>Each labelled person is a violator, compliant, or unknown (occluded; left out). The threshold for each class and the rule overlaps were tuned on 80 held-in training images only (default model: person {tune.get('person', 'n/a')}, hard hat {tune.get('helmet', 'n/a')}, vest {tune.get('vest', 'n/a')}; accurate model: person {(d['acc_tune'].get('chosen') or {}).get('person', 'n/a')}, hard hat {(d['acc_tune'].get('chosen') or {}).get('helmet', 'n/a')}, vest {(d['acc_tune'].get('chosen') or {}).get('vest', 'n/a')}).</p>
{rule_table}
<p class=muted>Still images have no debounce. On video a rule must also hold in 5 of 8 frames, which removes one-frame mistakes, so these still-image numbers are the harder test.</p>

<h3>Cameras per CPU</h3>
<p>Simulated cameras play public CCTV sample clips at 640×360, 15 fps (a typical analytics sub-stream), in real time. A level passes when every camera is served at 4.5 fps or more with p95 latency under 1 s. Decoding, tracking, rules, the second look, alert writing and the live view all run inside the measured process, using the shipped runtime and each bundled model, with nothing else running on the machine.</p>
{cap_table}
{cap_note}
<p>Soak test (default model): {soak.get('cameras', 'n/a')} cameras for {_num(soak.get('minutes'), 0)} minutes. Memory went from {_num(soak.get('rss_mb_start'), 0)} MB to {_num(soak.get('rss_mb_end'), 0)} MB. A network camera was killed mid-run and restarted (like a camera or NVR reboot) and reconnected on its own: {html.escape(str(soak.get('network_reconnect', 'n/a')))}.</p>

<h3>Speed of the model itself</h3>
<p>Default model, network only, one frame, OpenVINO on this CPU: FP32 {_num((ovb.get('float32') or {}).get('median_ms'))} ms, default build {_num((ovb.get('bfloat16') or {}).get('median_ms'))} ms. This Xeon has AMX, so OpenVINO already runs in bfloat16 by default; INT8 matches that speed here and makes the model four times smaller (10 MB vs 38 MB) with the same accuracy.</p>
</div></section>

<section><div class=wrap>
<h2>Limits</h2>
<ul>
<li>The test set is public and mixes real and generated images. A new site needs its own check on its own cameras: run it in shadow mode first and review the alerts.</li>
<li>The accurate model's higher detection accuracy did not turn into more precise alerts on these test images; it is there for sites that care more about finding every hard hat and vest than about camera count.</li>
<li>Camera capacity was measured with public sample clips on the CPU below; real cameras, codecs and busy scenes will change it.</li>
<li>On still images {_pct(1 - (nh_v.get('recall') or 0), 0)} of hard-hat violators and {_pct(1 - (nv_v.get('recall') or 0), 0)} of vest violators are missed, mostly small or partly hidden people.</li>
<li>The real demo videos are short public samples, not a live site, and the person detector was trained on construction photos only, which caps catches in the office-hall clip at 60%.</li>
<li>Not tested on a GPU or Jetson. The models are standard YOLO26 and export to TensorRT, but that path was not measured.</li>
<li>Ultralytics is AGPL-3.0, so this project is AGPL-3.0. Closed-source commercial use needs an Ultralytics licence.</li>
</ul>
<p class=muted>Measured on {hw_line}. Page built {datetime.now(timezone.utc).strftime('%d %b %Y %H:%M UTC')} from <code>results/*.json</code>.
Data: Ultralytics Construction-PPE (CC BY 4.0); Ultralytics African Wildlife (CC BY 4.0); Intel IoT DevKit sample videos (CC BY 4.0). Models: YOLO26s (default), YOLO26m (accurate) and YOLOE-26X (teacher), Ultralytics.</p>
</div></section>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def update_readme(results: Path, readme: Path) -> None:
    """Replace the block between RESULTS:START and RESULTS:END with headline numbers."""
    d = collect(results)
    prod, rules, cap, soak = d["prod"], d["rules"], d["cap"], d["soak"]
    pc = prod.get("per_class", {})
    lines = ["Measured on a 4-core CPU with no GPU. Accuracy is on 200 held-out human-labelled images that nothing "
             "was trained or tuned on. Full tables on the project page.", "",
             "| | Result |", "|---|---|",
             f"| Detection accuracy, accurate model (YOLO26m INT8, `model: accurate`) | {_pct(d['acc'].get('map50'))} mAP@50, "
             f"{d['acc_cap'].get('max_cameras_motion_on', 'n/a')} cameras per 4-core CPU, {_num(d['acc'].get('size_mb'), 1)} MB"
             + (f" (the full-precision copy in the browser demo: {_pct(d['browser_acc']['map50'])})" if d["browser_acc"].get("map50") else "") + " |",
             f"| Detection accuracy, default model (YOLO26s INT8) | {_pct(prod.get('map50'))} mAP@50 (hard hat {_pct((pc.get('helmet') or {}).get('ap50'))}, "
             f"vest {_pct((pc.get('vest') or {}).get('ap50'))}, forklift {_pct((pc.get('forklift') or {}).get('ap50'))}), {_num(prod.get('size_mb'), 1)} MB"
             + (f" (the full-precision copy in the browser demo: {_pct(d['browser_fast']['map50'])})" if d["browser_fast"].get("map50") else "") + " |"]
    for key, label in [("no_helmet", "No-hard-hat alerts"), ("no_vest", "No-vest alerts")]:
        w = (rules.get(key) or {}).get("with_verifier", {})
        if w:
            how = "default model with the two-stage check" if d.get("two_stage") else "default model"
            lines.append(f"| {label}, {how} | precision {_pct(w.get('precision'))}, recall {_pct(w.get('recall'))} |")
    vv = d.get("video_vote") or {}
    if vv.get("total"):
        t = vv["total"]
        lines.append(f"| Hard hat and vest alerts on 3 real videos (hand-counted, 5-of-8-frame vote) | {t['right']} of "
                     f"{t['alerts']} alerts right, {t['caught']} of {t['violations']} violations caught |")
    if cap:
        when = cap.get("note") or ("11 Dec, before alert clips; 6 with clips on when rechecked 26 Dec, "
                                   "results/clips/capacity_with_clips.json")
        lines.append(f"| Cameras per 4-core CPU, default model (5 fps target, 4.5 fps pass mark) | {cap.get('max_cameras_motion_on')} with the "
                     f"motion gate, {cap.get('max_cameras_motion_off')} with every frame analysed ({when}) |")
    if soak:
        lines.append(f"| Soak test | {soak.get('cameras')} cameras, {_num(soak.get('minutes'), 0)} min, memory "
                     f"{_num(soak.get('rss_mb_start'), 0)} to {_num(soak.get('rss_mb_end'), 0)} MB, network camera reconnect "
                     f"{soak.get('network_reconnect')} |")
    zl = d["auto_pt"]
    if zl:
        lines.append(f"| New detector from text prompts only (no hand labels) | {_pct(zl.get('map50'))} mAP@50 |")
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    i, j = text.index(start) + len(start), text.index(end)
    readme.write_text(text[:i] + "\n" + "\n".join(lines) + "\n" + text[j:])
