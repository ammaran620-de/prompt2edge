"""How long the browser demo takes to show something useful.

Two ways to check it:

  python scripts/demo_start.py bytes
      Counts the bytes a first-time visitor must download before something useful shows,
      for the old start (main) and the new one (working tree). No browser needed.
      Writes results/demo_start/bytes.json.

  python scripts/demo_start.py browser --url https://ammaran620-de.github.io/prompt2edge/demo/
      Opens the page in headless Chromium (needs `pip install playwright` and a browser),
      times when the recorded clip plays, presses "Run it live on this device" and times the
      first live check. Writes results/demo_start/browser_<label>.json.

  python scripts/demo_start.py first-alert
      Finds when the recorded clip on the start card first shows an alert (the red ALERT tag),
      counts the bytes needed to reach that moment and works out, for a few network speeds, how
      many seconds after opening the page the alert shows. These are calculations, not timings
      on a device. Writes results/demo_start/first_alert.json.

"Useful" means: a moving picture of the system at work. On the old page that was the first
live detection after pressing Start. On the new page it is the recorded clip.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "demo_start"

# Files on the path to the first useful picture, for a device without graphics acceleration
# (the fast model is picked there). The page itself and its two scripts come first in both.
PAGE = ["docs/demo/index.html", "docs/demo/ort/ort.webgpu.min.js", "docs/demo/core.js"]
OLD_PATH = PAGE + ["docs/demo/ort/ort-wasm-simd-threaded.asyncify.wasm", "docs/demo/weights/safety_fast.onnx"]
NEW_PATH = PAGE + ["docs/demo/media/recorded.jpg", "docs/demo/media/recorded.mp4"]
NEW_LIVE = NEW_PATH + ["docs/demo/ort/ort-wasm-simd-threaded.asyncify.wasm", "docs/demo/weights/safety_fast.onnx"]
# The old page also loaded all four camera videos at once (preload=auto) while the model downloaded.
OLD_EXTRA = ["docs/demo/media/gate.mp4", "docs/demo/media/hall.mp4", "docs/demo/media/corridor.mp4",
             "docs/demo/media/photos.mp4"]


def size_at(rev: str | None, path: str) -> int:
    if rev is None:
        return (ROOT / path).stat().st_size
    out = subprocess.run(["git", "cat-file", "-s", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"{path} not found at {rev}")
    return int(out.stdout)


def lfs_size(rev: str | None, path: str) -> int:
    """Model files may be Git LFS pointers in a clone; read the real size from the pointer then."""
    n = size_at(rev, path)
    if n < 400:
        blob = (ROOT / path).read_text(errors="ignore") if rev is None else subprocess.run(
            ["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True).stdout
        for line in blob.splitlines():
            if line.startswith("size "):
                return int(line.split()[1])
    return n


def bytes_report(old_rev: str) -> dict:
    def total(rev, paths):
        files = {p: lfs_size(rev, p) for p in paths}
        return {"files": files, "bytes": sum(files.values()), "MB": round(sum(files.values()) / 1048576, 2)}

    rep = {
        "what": "Bytes a first-time visitor downloads before something useful shows, device without graphics acceleration",
        "old": {"rev": old_rev, "useful_after": "press Start, then first live detection",
                "path": total(old_rev, OLD_PATH), "loaded_at_the_same_time": total(old_rev, OLD_EXTRA)},
        "new": {"rev": "working tree", "useful_after": "page load, recorded clip plays (no click)",
                "path": total(None, NEW_PATH),
                "to_first_live_check": total(None, NEW_LIVE)},
        "note": "Byte counts only. Time depends on the connection and the device; measure it with the browser command.",
    }
    rep["new"]["path"]["video_bytes_needed_to_start"] = "the clip is faststart, so playback starts before the whole 0.5 MB arrives"
    return rep


def browser_report(url: str, label: str, timeout_s: float) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit("Install playwright and a Chromium browser first: pip install playwright && playwright install chromium")
    rep = {"url": url, "label": label, "measured_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--disable-gpu"])
        page = b.new_context(viewport={"width": 390, "height": 844}).new_page()  # phone-sized screen
        t0 = time.monotonic()
        page.goto(url, wait_until="commit")
        page.wait_for_function("() => { const v = document.getElementById('recvid'); return v && v.currentTime > 0.2; }",
                               timeout=timeout_s * 1000)
        rep["recorded_clip_playing_s"] = round(time.monotonic() - t0, 2)
        t1 = time.monotonic()
        page.click("#go")
        page.wait_for_function("() => /\\d+ ms/.test(document.body.innerText) && document.getElementById('start').style.display == 'none'",
                               timeout=timeout_s * 1000)
        rep["first_live_check_after_click_s"] = round(time.monotonic() - t1, 2)
        rep["page_reports"] = page.evaluate("() => document.querySelector('.pill') ? document.querySelector('.pill').innerText : ''")
        b.close()
    return rep


CLIP = "docs/demo/media/recorded.mp4"
FIRST_LOAD = PAGE + ["docs/demo/media/recorded.jpg"]
# Network speeds for the estimate: (name, megabits per second, round trip in ms).
NETWORKS = [("good home or office line", 20.0, 30), ("typical 4G phone", 9.0, 60), ("weak phone signal", 1.6, 150)]
TAG_BOX = (0.80, 0.0, 1.0, 0.12)  # top-right corner of the clip, where the ALERT / WATCHING tag sits


def first_alert_in_clip(path: Path) -> float:
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    fps, i = cap.get(cv2.CAP_PROP_FPS), 0
    while True:
        ok, f = cap.read()
        if not ok:
            raise SystemExit(f"no ALERT tag found in {path}")
        h, w = f.shape[:2]
        x1, y1, x2, y2 = (int(TAG_BOX[0] * w), int(TAG_BOX[1] * h), int(TAG_BOX[2] * w), int(TAG_BOX[3] * h))
        b, g, r = [f[y1:y2, x1:x2, k].astype(int) for k in range(3)]
        if np.mean((r > 180) & (g < 120) & (b < 130)) > 0.15:  # the red tag fills part of the corner
            return round(i / fps, 2)
        i += 1


def first_alert_report(old_rev: str | None = None) -> dict:
    clip = ROOT / CLIP
    t = first_alert_in_clip(clip)
    before = None
    if old_rev:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "old.mp4"
            old.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", f"{old_rev}:{CLIP}"], capture_output=True,
                                           check=True).stdout)
            before = {"rev": old_rev, "first_alert_in_clip_s": first_alert_in_clip(old)}
    pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,pos,size",
                         "-of", "csv=p=0", str(clip)], capture_output=True, text=True, check=True).stdout.split()
    rows = [tuple(float(v) for v in line.split(",")) for line in pk if line.count(",") == 2]
    video_to_alert = int(max(pos + size for pts, size, pos in rows if pts <= t + 1e-6))
    video_first_frame = int(min(pos + size for pts, size, pos in rows))
    page = {f: (ROOT / f).stat().st_size for f in FIRST_LOAD}
    startup_bytes = sum(page.values()) + video_first_frame
    est = []
    for name, mbps, rtt in NETWORKS:
        bps = mbps * 1e6 / 8
        startup = 3 * rtt / 1000 + startup_bytes / bps  # connect, page, scripts and poster, start of the clip
        alert_at = max(startup + t, 2 * rtt / 1000 + (sum(page.values()) + video_to_alert) / bps)
        est.append({"network": name, "mbps": mbps, "round_trip_ms": rtt, "clip_starts_s": round(startup, 1),
                    "first_alert_shows_s": round(alert_at, 1)})
    return {"what": "When the start card's recorded clip first shows an alert, for a first-time visitor",
            "kind": "calculation from file sizes and the clip itself, not a timing on a device",
            "clip": CLIP, "clip_bytes": clip.stat().st_size, "first_alert_in_clip_s": t,
            "bytes_before_first_alert": {"page_files": page, "clip_up_to_alert": video_to_alert,
                                         "total": sum(page.values()) + video_to_alert},
            "assumes": "the clip autoplays once its first frame arrives and downloads faster than it plays; "
                       "no time for the browser itself to start",
            "estimates": est, "before": before}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("bytes")
    a.add_argument("--old", default="main", help="git revision of the old page")
    w = sub.add_parser("browser")
    w.add_argument("--url", required=True)
    w.add_argument("--label", default="after")
    w.add_argument("--timeout", type=float, default=300)
    fa = sub.add_parser("first-alert")
    fa.add_argument("--old", help="git revision whose clip to compare with")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "bytes":
        rep, out = bytes_report(args.old), OUT / "bytes.json"
    elif args.cmd == "first-alert":
        rep, out = first_alert_report(args.old), OUT / "first_alert.json"
    else:
        rep, out = browser_report(args.url, args.label, args.timeout), OUT / f"browser_{args.label}.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
