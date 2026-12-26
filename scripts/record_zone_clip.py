"""Record the restricted-area clip: the gate video run through the real pipeline, with large captions.

    python scripts/record_zone_clip.py --out restricted_area.mp4

The detections, zone and alerts in the clip are what the system produced on this run (same steps as
scripts/zone_eval.py). The captions are written here and only describe what the run shows.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2e.runtime.overlay import draw, draw_zones  # noqa: E402
from scripts.zone_eval import run, score  # noqa: E402

W, H, FPS = 1280, 720, 15
BG, CREAM, MUTED, RED = (28, 27, 25), (242, 234, 216), (184, 173, 153), (229, 72, 77)
FONTS = ROOT / "p2e" / "assets" / "fonts"


def font(size, bold=True):
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def card(lines: list[tuple[str, int, tuple, bool]]) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    total = sum(s + 26 for _, s, _, _ in lines)
    y = (H - total) // 2
    for text, size, colour, bold in lines:
        f = font(size, bold)
        d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=colour)
        y += size + 26
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def fit(d: ImageDraw.ImageDraw, text: str, size: int, width: int) -> ImageFont.FreeTypeFont:
    """The largest bold font up to `size` that keeps `text` within `width` pixels."""
    while size > 20 and d.textlength(text, font=font(size)) > width:
        size -= 2
    return font(size)


def caption_frame(frame: np.ndarray, title: str, caption: str, alert: bool) -> np.ndarray:
    """Large type so the clip still reads at phone width (about a quarter of this size).

    The left of the top bar stays clear for the page's own "Recorded" label."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle((0, 0, W, 96), fill=BG + (235,))
    tag = "ALERT" if alert else "WATCHING"
    tf = font(44)
    tw = d.textlength(tag, font=tf)
    d.rounded_rectangle((W - tw - 64, 14, W - 20, 82), 12, fill=RED if alert else (62, 58, 52))
    d.text((W - tw - 42, 22), tag, font=tf, fill=(255, 255, 255) if alert else CREAM)
    f = fit(d, title, 40, W - tw - 120 - 300)
    d.text((W - tw - 84 - d.textlength(title, font=f), 26), title, font=f, fill=CREAM)
    if caption:
        f = fit(d, caption, 64, W - 48)
        cw = d.textlength(caption, font=f)
        d.rectangle((0, H - 112, W, H), fill=BG + (235,))
        d.text(((W - cw) / 2, H - 94), caption, font=f, fill=CREAM)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "results/zones/gate_hand_count.json"))
    ap.add_argument("--start", type=float, default=14.0)
    ap.add_argument("--end", type=float, default=38.5)
    ap.add_argument("--intro", type=float, default=0.0, help="seconds of title card before the video (0: none)")
    ap.add_argument("--width", type=int, default=854, help="width of the saved clip")
    ap.add_argument("--poster", help="also save the first alert frame here, as the page's still image")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = json.loads(Path(a.labels).read_text())
    frames: list[tuple[float, np.ndarray, list, set]] = []
    last = {"tracks": [], "alerting": {}}

    def on_frame(t, frame, tr, alerts, analysed):
        if analysed:
            # copy now: the tracker updates its Track objects in place on later frames
            last["tracks"] = [type(x)(x.track_id, x.cls, x.box.copy(), x.score) for x in tr[0]]
            last["zones"] = tr[1].zone_overlay
        for al in alerts:
            if al["t"] <= t <= al["t"] + 3.0:
                last["alerting"][al["track"]] = "restricted_area"
            else:
                last["alerting"].pop(al["track"], None)
        if a.start <= t <= a.end:
            frames.append((t, frame.copy(), list(last["tracks"]), dict(last["alerting"]), last.get("zones", [])))

    alerts, _ = run(ROOT / lab["video"], lab["zone"], "builtin", 5.0, True, on_frame=on_frame)
    res = score(alerts, lab["people"])
    delays = [r["delay_s"] for r in res["alerts"] if r["result"] == "correct"]

    def caption(t):
        hits = [r for r in res["alerts"] if r["result"] == "correct"]
        for i, r in enumerate(hits):
            if r["t"] <= t <= r["t"] + 4.0:
                return f"Alert {r['delay_s']:.1f} s after stepping in"
        if hits and t < hits[0]["t"]:
            return "A worker walks into the marked bay"
        first_out = next(p["in_zone"][1] for p in lab["people"] if hits and p["id"] == hits[0]["person"])
        if len(hits) > 1 and hits[0]["t"] + 4 < t < first_out:
            return "One alert per person, not one per frame"
        if len(hits) > 1 and hits[1]["t"] - 2.5 <= t < hits[1]["t"]:
            return "A second worker steps over the tape"
        return ""

    from p2e.config import load_spec
    from p2e.assets import resolve
    names = load_spec(resolve("builtin", "spec")).class_names
    out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-vf", f"scale={a.width}:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                            "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    intro = card([("Restricted-area alerts", 80, CREAM, True), ("on a normal CPU, no GPU", 52, MUTED, False),
                  ("Recorded run on a sample warehouse video", 40, MUTED, False)])
    for _ in range(int(a.intro * FPS)):
        out.stdin.write(intro.tobytes())
    n_written, first_alert_s, poster_saved = int(a.intro * FPS), None, False
    for t, frame, tracks, alerting, zones in frames:
        img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_CUBIC)
        sx = W / frame.shape[1]
        scaled = [type(tr)(tr.track_id, tr.cls, tr.box * sx, tr.score) for tr in tracks]
        img = draw(draw_zones(img, zones), names, scaled, alerting, gear=False)  # this camera runs only the zone rule
        img = caption_frame(img, "Gate camera · restricted area", caption(t), bool(alerting))
        if alerting and first_alert_s is None:
            first_alert_s = round(n_written / FPS, 2)
        if alerting and a.poster and not poster_saved and n_written / FPS >= first_alert_s + 0.5:
            cv2.imwrite(a.poster, cv2.resize(img, (a.width, int(H * a.width / W))), [cv2.IMWRITE_JPEG_QUALITY, 82])
            poster_saved = True
        out.stdin.write(img.tobytes())
        n_written += 1
    outro = card([(f"{res['correct']} of {res['entries']} entries caught", 80, CREAM, True),
                  (f"{res['false_alarms']} false alarms", 56, CREAM, False),
                  (f"alert {min(delays):.1f} to {max(delays):.1f} s after stepping in", 48, CREAM, False),
                  ("Hand count of every entry in the full 76 s video", 36, MUTED, False)])
    for _ in range(int(2.5 * FPS)):
        out.stdin.write(outro.tobytes())
    out.stdin.close()
    out.wait()
    print(json.dumps({"out": a.out, "seconds": round(n_written / FPS + 2.5, 1), "first_alert_s": first_alert_s,
                      **{k: res[k] for k in ("correct", "entries", "false_alarms")}}))


if __name__ == "__main__":
    main()
