"""Browser demo start: recorded clip first, live run on request, download progress, retry and caching.

The JavaScript checks run in Node with small stand-ins for the browser; they skip when Node is missing.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"
PAGE = (DEMO / "index.html").read_text()


def node():
    n = shutil.which("node")
    if n is None:
        pytest.skip("node not installed")
    return n


def run_js(tmp_path, code):
    f = tmp_path / "t.mjs"
    f.write_text(code)
    out = subprocess.run([node(), str(f)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_demo_scripts_parse(tmp_path):
    for i, js in enumerate(re.findall(r"<script>(.*?)</script>", PAGE, re.S)):
        f = tmp_path / f"s{i}.js"
        f.write_text("(async () => {" + js + "\n})")
        subprocess.run([node(), "--check", str(f)], check=True)
    for name in ("sw.js", "core.js"):
        subprocess.run([node(), "--check", str(DEMO / name)], check=True)


def test_start_card_shows_a_labelled_recording_and_a_live_button():
    assert re.search(r'<video id=recvid src="media/recorded.mp4"[^>]*autoplay[^>]*muted', PAGE)
    assert "<span class=recbadge>Recorded</span>" in PAGE
    assert "<button id=go>Run it live on this device</button>" in PAGE
    assert "<button id=retry hidden>" in PAGE
    clip = DEMO / "media" / "recorded.mp4"
    assert clip.stat().st_size < 1_000_000
    # faststart: the index (moov) comes before the media data, so playback starts early
    head = clip.read_bytes()[:4096]
    assert 0 <= head.find(b"moov") < head.find(b"mdat") or b"mdat" not in head


def test_nothing_heavy_loads_before_the_live_run():
    # camera videos wait for the live run, and the old eager wildlife download is gone
    assert "preload=' + (S.live ? 'auto' : 'none') + '" in PAGE
    assert "preload=auto></video><canvas" not in PAGE
    assert "session(SYSTEMS.wildlife" not in PAGE


def test_summary_page_has_the_three_buttons_first():
    brief = (ROOT / "docs" / "brief" / "index.html").read_text()
    labels = re.findall(r'<a class="btn p" href="[^"]+">([^<]+)</a>', brief)
    assert labels[:3] == ["Watch the clip", "Try the demo", "Test it on your cameras"]
    assert "<section id=test>" in brief


DOWNLOAD = PAGE[PAGE.index("const SIZES"):PAGE.index("async function session(")]


def test_download_shows_mb_and_percent_and_fails_cleanly(tmp_path):
    code = """
const els = {}; const $ = id => els[id] || (els[id] = {hidden: true, textContent: '', querySelector: () => ({style: {}})});
let fail = false;
globalThis.fetch = async url => {
  if (fail) return new Response('nope', {status: 404});
  const n = SIZES[url], chunk = 1 << 20; let sent = 0;
  return new Response(new ReadableStream({pull(c) { if (sent >= n) return c.close(); const k = Math.min(chunk, n - sent); sent += k; c.enqueue(new Uint8Array(k)); }}));
};
SRC
const seen = [];
const orig = fetchWithProgress;
fetchWithProgress = async (u, cb) => orig(u, g => { cb(g); seen.push($('progtxt').textContent); });
await prepare(['weights/wildlife.onnx'], 'the wildlife model');
const first = seen[0], last = seen[seen.length - 1], done = $('progtxt').textContent;
fail = true; let err = '';
delete bytes['weights/safety_fast.onnx'];
try { await prepare(['weights/safety_fast.onnx'], 'x'); } catch (e) { err = e.message; }
console.log(JSON.stringify({first, last, done, err, kept: bytes['weights/wildlife.onnx'].length}));
""".replace("SRC", DOWNLOAD.replace("async function fetchWithProgress", "var fetchWithProgress = async function"))
    r = run_js(tmp_path, code)
    assert r["first"] == "Downloading the wildlife model: 1.0 of 9.3 MB (10%)"
    assert r["last"] == "Downloading the wildlife model: 9.3 of 9.3 MB (100%)"
    assert r["done"].startswith("Downloaded 9.3 MB")
    assert "HTTP 404" in r["err"]
    assert r["kept"] == 9794736


def test_retry_button_appears_after_a_failed_start():
    body = PAGE[PAGE.index("async function startLive"):PAGE.index("function buildGridPause")]
    assert "catch (e)" in body and "$('retry').hidden = false" in body
    assert "$('retry').onclick = () => startLive(" in PAGE


def test_service_worker_keeps_models_and_still_isolates(tmp_path):
    code = """
const store = new Map(), handlers = {}; let fetched = [];
globalThis.self = {location: {origin: 'https://x.test'}, skipWaiting() {}, clients: {claim: async () => {}},
  addEventListener: (t, f) => handlers[t] = f};
const deleted = [];
globalThis.caches = {open: async () => ({match: async u => store.get(u)?.clone(), put: async (u, r) => store.set(u, r)}),
  keys: async () => ['p2e-models-v0', 'p2e-models-v1', 'p2e-models-v2', 'other'], delete: async k => deleted.push(k)};
globalThis.fetch = async r => { fetched.push(r.url); return new Response('data', {status: 200}); };
await import(process.argv[2] || 'SW');
async function get(url, headers = {}) {
  let p; handlers.fetch({request: new Request(url, {headers}), respondWith: x => p = x}); return p;
}
const a = await get('https://x.test/prompt2edge/demo/weights/safety_fast.onnx');
await new Promise(r => setTimeout(r, 10));
const b = await get('https://x.test/prompt2edge/demo/weights/safety_fast.onnx');
const n1 = fetched.length;
await get('https://x.test/prompt2edge/demo/media/gate.mp4'); await get('https://x.test/prompt2edge/demo/media/gate.mp4');
await get('https://x.test/prompt2edge/demo/weights/wildlife.onnx', {range: 'bytes=0-9'});
let w; handlers.activate({waitUntil: x => w = x}); await w;
console.log(JSON.stringify({modelFetches: n1, total: fetched.length, coep: b.headers.get('cross-origin-embedder-policy'),
  coop: a.headers.get('cross-origin-opener-policy'), body: await b.text(), deleted}));
""".replace("'SW'", json.dumps((DEMO / "sw.js").as_uri()))
    r = run_js(tmp_path, code)
    assert r["modelFetches"] == 1          # second visit served from the saved copy
    assert r["total"] == 4                 # videos and range requests are never saved
    assert r["coep"] == "require-corp" and r["coop"] == "same-origin" and r["body"] == "data"
    assert r["deleted"] == ["p2e-models-v0", "p2e-models-v1"]  # new model files: the old saved copies go


def test_miss_analysis_uses_the_training_validation_split(tmp_path):
    """The miss study must read the training run's validation images, never the 200 test images."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import cv2
    import numpy as np
    from miss_analysis import internal_val
    from p2e.datasets import remap_dataset
    src = tmp_path / "ppe" / "images" / "train"
    src.mkdir(parents=True)
    for i in range(30):
        cv2.imwrite(str(src / f"img{i:02d}.jpg"), np.zeros((8, 8, 3), np.uint8))
    picked = {p.stem for p in internal_val(tmp_path / "ppe")}
    out = remap_dataset(src, {}, ["person"], tmp_path / "out")
    val = {p.stem.split("__", 1)[1] for p in (out.parent / "images" / "val").iterdir()}
    assert picked == val and len(picked) == 3


def test_browser_zone_check_matches_the_server(tmp_path):
    """The demo judges zones in JavaScript; it must agree with p2e.runtime.rules.in_zone, cut-off people included."""
    import numpy as np
    from p2e.runtime.rules import in_zone
    wh = [1000, 1000]
    zones = [[[0.3, 0.6], [0.7, 0.6], [0.7, 0.97], [0.3, 0.97]], [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]],
             [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]], [[0.3, 0.6], [0.7, 0.6], [0.7, 0.9], [0.3, 0.9]]]
    boxes = [[470, 500, 530, 1000], [820, 500, 880, 1000], [470, 300, 530, 1000], [470, 500, 530, 950],
             [220, 400, 280, 600], [720, 400, 780, 600], [470, 500, 530, 990], [470, 300, 530, 700]]
    cases = [(b, z) for b in boxes for z in zones]
    expected = [bool(in_zone(np.array(b, np.float32), z, tuple(wh))) for b, z in cases]
    code = f"""
import {{ createRequire }} from 'module'; const require = createRequire(import.meta.url);
const P2E = require({json.dumps(str(DEMO / 'core.js'))});
console.log(JSON.stringify({json.dumps(cases)}.map(([b, z]) => P2E.inZone(b, z, {wh}))));
"""
    assert run_js(tmp_path, code) == expected
    assert True in expected and False in expected


def test_browser_two_stage_check_matches_the_server(tmp_path):
    """The demo's close-up crop and two-stage vote must match p2e/runtime/twostage.py and its settings file."""
    import numpy as np
    import yaml

    from p2e.assets import TWOSTAGE
    from p2e.runtime import twostage
    from p2e.runtime.rules import violates
    from p2e.config import load_spec

    cfg = yaml.safe_load((TWOSTAGE / "twostage.yaml").read_text())
    for name, region, size, model in (("no_helmet", "top", 160, "hardhat_cls"), ("no_vest", "torso", 128, "vest_cls")):
        part = re.search(name + r": \{file: 'weights/" + model + r"\.onnx', size: (\d+), region: '(\w+)', threshold: ([\d.]+), mode: '(\w+)'\}", PAGE)
        assert part, name
        assert (int(part[1]), part[2], float(part[3]), part[4]) == (size, region, cfg[name]["threshold"], cfg[name]["mode"])
        assert (DEMO / "weights" / (model + ".onnx")).stat().st_size > 1_000_000
    # crop windows: record which pixels square_crop takes, by cropping an image whose pixels hold their own coordinates
    w, h = 640, 360
    boxes = [[100, 50, 160, 300], [600, 10, 640, 200], [0, 0, 30, 40], [300, 340, 310, 360], [10, 10, 12, 14]]
    expected = []
    for b in boxes:
        for region in ("top", "torso"):
            x1, y1, x2, y2 = twostage.region_box(np.array(b, np.float32), region)
            cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.3
            a, bb, c, d = int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
            ok = twostage.square_crop(np.zeros((h, w, 3), np.uint8), np.array(b, np.float32), region, 8) is not None
            expected.append({"x": a, "y": bb, "w": c - a, "h": d - bb} if ok else None)
    # votes: mode both needs the detector check too; a person outside a rule's zone never votes
    spec = load_spec(ROOT / "p2e" / "assets" / "ppe.yaml")
    rule = next(r for r in spec.rules if r.name == "no_helmet")
    person = np.array([100, 100, 200, 400], np.float32)
    hat = np.array([120, 100, 180, 150], np.float32)
    det_missing = [bool(violates(rule, spec, type("T", (), {"box": person, "cls": 0})(), tr, (w, h))) for tr in
                   ([], [type("T", (), {"box": hat, "cls": spec.class_names.index("helmet")})()])]
    assert det_missing == [True, False]
    code = f"""
import {{ createRequire }} from 'module'; const require = createRequire(import.meta.url);
const P2E = require({json.dumps(str(DEMO / 'core.js'))});
const crops = {json.dumps(boxes)}.flatMap(b => ['top', 'torso'].map(r => P2E.squareRegion(b, r, {w}, {h})));
const names = {json.dumps(spec.class_names)}, rule = {{name: 'no_helmet', kind: 'missing_item', params: {{subject: 'person', item: 'helmet', region: 'top', min_overlap: 0.2}}}};
const zoned = {{...rule, params: {{...rule.params, polygon: [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}}}};
const p = {{cls: 0, box: [100, 100, 200, 400]}}, hat = [{{cls: names.indexOf('helmet'), box: [120, 100, 180, 150]}}];
const votes = [P2E.twoStageVote(rule, names, p, [], [{w}, {h}], 0.3, 0.2, 'both'), P2E.twoStageVote(rule, names, p, hat, [{w}, {h}], 0.3, 0.2, 'both'),
  P2E.twoStageVote(rule, names, p, hat, [{w}, {h}], 0.5, 0.45, 'two'), P2E.twoStageVote(rule, names, p, [], [{w}, {h}], 0.1, 0.2, 'both'),
  P2E.twoStageVote(rule, names, p, [], [{w}, {h}], null, 0.2, 'two'), P2E.twoStageVote(zoned, names, p, [], [{w}, {h}], 0.9, 0.2, 'two')];
const r = new P2E.Rules({{rules: [{{...rule, min_frames: 2, window: 3, cooldown_s: 30}}], classes: names}});
const fired = [0, 1, 2].map(i => r.update([{{id: 7, ...p}}].concat(hat), i * 200, [{w}, {h}], () => true).length);
console.log(JSON.stringify({{crops, votes, fired}}));
"""
    got = run_js(tmp_path, code)
    assert got["crops"] == expected
    assert None in expected
    # both: classifier yes and detector yes -> alert vote; detector sees a hat -> no; two: classifier alone; zone
    assert got["votes"] == [True, False, True, False, False, False]
    # the judge overrides the detector check: a hat is in view, yet the classifier's votes raise the alert
    assert got["fired"] == [0, 1, 0]


def test_recorded_clip_shows_an_alert_within_three_seconds():
    """The start card's clip must show a real alert fast: a client may give the page only seconds."""
    pytest.importorskip("cv2")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from demo_start import first_alert_in_clip
    assert first_alert_in_clip(DEMO / "media" / "recorded.mp4") <= 3.0
    saved = json.loads((ROOT / "results" / "demo_start" / "first_alert.json").read_text())
    assert saved["clip_bytes"] == (DEMO / "media" / "recorded.mp4").stat().st_size  # the result file is for this clip


def test_page_load_does_not_reload_and_restart_the_clip():
    # the one reload for CPU threads happens only after "Run it live", then the live start carries on by itself
    assert PAGE.count("location.reload()") == 1
    body = PAGE[PAGE.index("async function isolateThenReload"):]
    assert body.index("location.reload()") < body.index("\n}")
    assert "$('go').onclick = async () => { $('go').disabled = true; if (await isolateThenReload(active)) return;" in PAGE
    assert "if (sessionStorage.getItem('p2e-golive'))" in PAGE


def test_start_card_puts_the_button_right_under_the_clip():
    card = PAGE[PAGE.index("<div id=start>"):PAGE.index("<div id=lb>")]
    assert card.index("recvid") < card.index("<p class=lead>") < card.index("<button id=go>") < card.index("<p class=small>")


def _top_numbers():
    """The three numbers at the top of the README and pages, recomputed from the results files."""
    res = ROOT / "results"
    vv = json.loads((res / "twostage" / "video_vote.json").read_text())["settings"]["two_stage"]["total"]
    zone = json.loads((res / "zones" / "gate_eval_builtin.json").read_text())
    cap = json.loads((res / "twostage" / "capacity.json").read_text())
    cams = min(cap["max_cameras_motion_on"], cap["max_cameras_motion_off"])
    return vv, zone, cams


def test_top_numbers_match_the_results_files():
    vv, zone, cams = _top_numbers()
    assert (vv["right"], vv["alerts"], vv["caught"], vv["violations"]) == (20, 20, 20, 26)
    assert (zone["correct"], zone["entries"], zone["false_alarms"]) == (3, 3, 0)
    assert max(a["delay_s"] for a in zone["alerts"] if a["result"] == "correct") == 0.7
    assert cams == 6
    readme = (ROOT / "README.md").read_text()
    top = readme[:readme.index("## The video wall")]
    project = (ROOT / "docs" / "index.html").read_text()
    for text in (top, project, PAGE):
        assert "20 of 20" in text and "3 of 3" in text and "6 cameras" in text
    assert "8 cameras" not in top and "mAP" not in top


def test_top_of_readme_has_the_free_test_and_limits():
    readme = (ROOT / "README.md").read_text()
    top = readme[:readme.index("## The video wall")]
    assert "issues/new?template=free-test.md" in top and "do not attach footage" in top
    assert "Known limits" in top and "20 of 26" in top
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "free-test.md").exists()
    assert (ROOT / "docs" / "assets" / "clip" / "restricted_area_alert.gif").stat().st_size < 1_200_000
    project = (ROOT / "docs" / "index.html").read_text()
    assert 'id=free-test' in project and "What this project shows" not in project
    assert 'href="../#free-test"' in PAGE
