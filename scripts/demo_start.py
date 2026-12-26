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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("bytes")
    a.add_argument("--old", default="main", help="git revision of the old page")
    w = sub.add_parser("browser")
    w.add_argument("--url", required=True)
    w.add_argument("--label", default="after")
    w.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "bytes":
        rep, out = bytes_report(args.old), OUT / "bytes.json"
    else:
        rep, out = browser_report(args.url, args.label, args.timeout), OUT / f"browser_{args.label}.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
