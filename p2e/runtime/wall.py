"""Video wall: one 1920x1080 operator screen drawn from the live engine state.

Charcoal and cream, large type, three clear sections: the camera grid on the left, the counts and newest
alerts on the right, and the alert timeline under them. A camera that alerted in the last few seconds gets
a red frame. Served as /wall.jpg and /wall.mjpg, and used by scripts/record_wall.py to record the demo
video. Everything shown comes from Engine.status(), the camera states and the alert sink.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from p2e.assets import ASSETS
from p2e.timezones import zone

W, H = 1920, 1080
# RGB palette
BG = (28, 27, 25)          # charcoal
PANEL = (38, 36, 33)       # raised charcoal
LINE = (62, 58, 52)
CREAM = (242, 234, 216)    # main text and "compliant"
MUTED = (184, 173, 153)    # secondary text
RED = (229, 72, 77)        # violation
AMBER = (224, 163, 58)
PLUM = (190, 150, 200)
SLATE = (140, 170, 200)
SAND = (214, 178, 130)
RULE_COLOURS = {"no_helmet": RED, "no_vest": AMBER, "person_near_forklift": PLUM, "restricted_area": SLATE}
RULE_NAMES = {"no_helmet": "No hard hat", "no_vest": "No vest", "person_near_forklift": "Near forklift",
              "restricted_area": "Restricted area"}
PALETTE = [AMBER, PLUM, SLATE, SAND]  # rules of other systems, in spec order


@lru_cache(maxsize=24)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ASSETS / "fonts" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def _rule_name(r: str, labels: dict | None = None) -> str:
    return (labels or {}).get(r) or RULE_NAMES.get(r, r.replace("_", " ").capitalize())


def _rule_colour(r: str, order: list[str]) -> tuple[int, int, int]:
    if r in RULE_COLOURS:
        return RULE_COLOURS[r]
    return PALETTE[order.index(r) % len(PALETTE)] if r in order else RED


def _chips(d: ImageDraw.ImageDraw, x: int, views: list[tuple[str, bool]]) -> None:
    """The system toggle, drawn the way the dashboard shows it: the active system filled cream."""
    f = font(20, True)
    total = sum(d.textlength(v, font=f) + 44 for v, _ in views) + 8
    d.rounded_rectangle((x, 32, x + total, 78), 23, fill=PANEL, outline=LINE)
    cx = x + 4
    for label, active in views:
        w = d.textlength(label, font=f) + 40
        if active:
            d.rounded_rectangle((cx, 36, cx + w, 74), 19, fill=CREAM)
        d.text((cx + 20, 43), label, font=f, fill=BG if active else MUTED)
        cx += w + 4


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _paste_bgr(canvas: Image.Image, img: np.ndarray, box: tuple[int, int, int, int], cover: bool = False) -> None:
    """Fit (or cover) a BGR image into box = (x, y, w, h)."""
    x, y, w, h = box
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih) if cover else min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if cover:
        ox, oy = (nw - w) // 2, (nh - h) // 2
        r = r[oy:oy + h, ox:ox + w]
        nw, nh = w, h
    canvas.paste(Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)), (x + (w - nw) // 2, y + (h - nh) // 2))


def _local(a: dict, tz) -> str:
    """An alert's time in the site's zone, e.g. 15:31:22 PKT."""
    try:
        return datetime.fromisoformat(a["at_utc"]).astimezone(tz).strftime("%H:%M:%S %Z")
    except (KeyError, ValueError):
        return ""


def _ts(a: dict) -> float | None:
    try:
        return datetime.fromisoformat(a["at_utc"]).timestamp()
    except (KeyError, ValueError):
        return None


def _timeline(alerts: list[dict], now: float, span_s: int = 180, bucket_s: int = 10) -> list[dict[str, int]]:
    n = span_s // bucket_s
    out: list[dict[str, int]] = [dict() for _ in range(n)]
    for a in alerts:
        t = _ts(a)
        if t is None:
            continue
        k = n - 1 - int((now - t) // bucket_s)
        if 0 <= k < n:
            out[k][a["rule"]] = out[k].get(a["rule"], 0) + 1
    return out


def _section(d: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    d.text((x, y), text.upper(), font=font(17, True), fill=MUTED)


def render(engine, title: str = "Prompt2Edge", subtitle: str | None = None, now: float | None = None,
           views: list[tuple[str, bool]] | None = None, note: str | None = None) -> np.ndarray:
    """Draw the wall for the engine's current state; returns a BGR image. `views` draws the system toggle
    (label, active) in place of the subtitle; `note` replaces the second-look line under the counts."""
    now = time.time() if now is None else now
    st = engine.status()
    disp = st.get("display") or {}
    one, many = (disp.get("subject") or ["person", "people"])[:2]
    event = disp.get("event", "alert")
    safety = event == "alert"
    order = [r["name"] for r in st.get("rules", [])]
    labels = {r["name"]: r.get("label") for r in st.get("rules", []) if r.get("label")}
    subtitle = subtitle or disp.get("title", "Site safety")
    cams = st["cameras"]
    recent = list(engine.sink.recent[-200:])
    alerts = list(reversed(recent))  # newest first
    snap_dir = Path(engine.sink.out_dir) / "snapshots"
    names = {c["id"]: c.get("name") or c["id"] for c in cams}

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # header
    d.text((48, 30), title, font=font(34, True), fill=CREAM)
    if views:
        _chips(d, int(48 + d.textlength(title, font=font(34, True)) + 28), views)
    else:
        d.text((48 + d.textlength(title, font=font(34, True)) + 18, 42), subtitle, font=font(22), fill=MUTED)
    up = sum(1 for c in cams if c["connected"])
    model = str(st.get("model", "")).split(" (")[0].replace(" INT8", "")
    parts = [(f"{up} of {len(cams)} cameras online", CREAM if up == len(cams) else RED),
             ("Shadow mode" if st.get("shadow") else "Live alerts", AMBER if st.get("shadow") else CREAM),
             (f"Model {model}", MUTED)]
    tz = zone(st.get("timezone"))
    clock = datetime.fromtimestamp(now, tz).strftime("%H:%M:%S %Z")
    x = W - 48 - d.textlength(clock, font=font(26, True))
    d.text((x, 38), clock, font=font(26, True), fill=CREAM)
    x -= 40
    for text, colour in reversed(parts):
        x -= d.textlength(text, font=font(20))
        d.text((x, 42), text, font=font(20), fill=colour)
        x -= 34
        d.ellipse((x + 12, 51, x + 20, 59), fill=LINE)
    d.line((48, 104, W - 48, 104), fill=LINE, width=1)

    # cameras: 2 x 2 grid
    recent_cams = {a["camera_id"] for a in alerts if (t := _ts(a)) is not None and now - t <= 3}
    gx, gy, tw, th, hdr, gx_gap, gy_gap = 48, 128, 640, 360, 52, 24, 28
    for i, c in enumerate(cams[:4]):
        cx = gx + (i % 2) * (tw + gx_gap)
        cy = gy + (i // 2) * (hdr + th + gy_gap)
        alerting = c["id"] in recent_cams
        d.ellipse((cx, cy + 15, cx + 12, cy + 27), fill=CREAM if c["connected"] else RED)
        d.text((cx + 24, cy + 8), names[c["id"]], font=font(23, True), fill=CREAM)
        n_now = c.get("objects_now", c["people_now"]) if not safety else c["people_now"]
        info = f"{_plural(n_now, one, many)}   ·   {_plural(c['alerts'], event, event + 's')}"
        d.text((cx + tw - d.textlength(info, font=font(19)), cy + 12), info, font=font(19), fill=MUTED)
        vx, vy = cx, cy + hdr
        frame = engine.cameras[c["id"]].live_frame
        d.rounded_rectangle((vx, vy, vx + tw, vy + th), 14, fill=(0, 0, 0))
        if frame is not None and c["connected"]:
            _paste_bgr(img, frame, (vx, vy, tw, th))
        else:
            msg = "Camera offline, reconnecting" if not c["connected"] else "Starting"
            d.text((vx + tw / 2 - d.textlength(msg, font=font(24)) / 2, vy + th / 2 - 14), msg, font=font(24),
                   fill=RED if not c["connected"] else MUTED)
        if alerting:
            frame_c = RED if safety else AMBER
            d.rounded_rectangle((vx - 3, vy - 3, vx + tw + 3, vy + th + 3), 16, outline=frame_c, width=5)
            label = "Violation" if safety else event.capitalize()
            d.rounded_rectangle((vx + 16, vy + th - 54, vx + 32 + d.textlength(label, font=font(22, True)), vy + th - 16), 10, fill=frame_c)
            d.text((vx + 24, vy + th - 49), label, font=font(22, True), fill=(255, 255, 255) if safety else BG)

    # right column: counts
    px = 1400
    pw = W - 48 - px
    _section(d, px, 128, "Since start")
    by_rule: dict[str, int] = {}
    for a in recent:
        by_rule[a["rule"]] = by_rule.get(a["rule"], 0) + 1
    top = order[:2] if order else ["no_helmet", "no_vest"]
    stats = [(sum(c["alerts"] for c in cams), event + "s", CREAM)] + \
            [(by_rule.get(r, 0), _rule_name(r, labels).lower(), _rule_colour(r, order)) for r in top]
    sw = (pw - 2 * 16) // 3
    for k, (v, lab, colour) in enumerate(stats):
        sx = px + k * (sw + 16)
        d.rounded_rectangle((sx, 160, sx + sw, 268), 14, fill=PANEL)
        d.text((sx + 18, 170), str(v), font=font(46, True), fill=colour)
        d.text((sx + 18, 230), lab, font=font(18), fill=MUTED)
    line = note or f"Second look stopped {st.get('verifier_rejected', 0)} of {st.get('verifier_checked', 0)}"
    d.text((px, 284), line, font=font(19), fill=MUTED)

    # latest alerts
    _section(d, px, 334, f"Latest {event}s")
    fy = 368
    if not alerts:
        d.rounded_rectangle((px, fy, px + pw, fy + 96), 14, fill=PANEL)
        d.text((px + 20, fy + 34), f"No {event}s yet", font=font(22), fill=MUTED)
    for a in alerts[:4]:
        d.rounded_rectangle((px, fy, px + pw, fy + 100), 14, fill=PANEL)
        sp = snap_dir / a.get("snapshot", "")
        thumb = cv2.imread(str(sp)) if sp.is_file() else None
        if thumb is not None:
            x1, y1, x2, y2 = (int(v) for v in a.get("box", [0, 0, thumb.shape[1], thumb.shape[0]]))
            cxm, cym = (x1 + x2) / 2, (y1 + y2) / 2
            half_h = max((y2 - y1) * 0.75, 60)
            half_w = half_h * 4 / 3
            xa, xb = int(max(0, cxm - half_w)), int(min(thumb.shape[1], cxm + half_w))
            ya, yb = int(max(0, cym - half_h)), int(min(thumb.shape[0], cym + half_h))
            crop = thumb[ya:yb, xa:xb] if xb > xa and yb > ya else thumb
            _paste_bgr(img, crop, (px + 12, fy + 12, 101, 76), cover=True)
        colour = _rule_colour(a["rule"], order)
        tx = px + 132
        d.text((tx, fy + 10), _rule_name(a["rule"], labels), font=font(24, True), fill=colour)
        d.text((tx, fy + 42), names.get(a["camera_id"], a["camera_id"]), font=font(19), fill=CREAM)
        d.text((tx, fy + 68), _local(a, tz), font=font(17), fill=MUTED)
        fy += 110

    # timeline
    ty = H - 48 - 196
    _section(d, px, ty, "Last 3 minutes")
    buckets = _timeline(recent, now)
    legend = order[:4] if order else ["no_helmet", "no_vest", "person_near_forklift"]
    peak = max([sum(b.values()) for b in buckets] + [1])
    cx0, cy0, cw, ch = px, ty + 34, pw, 112
    d.rounded_rectangle((cx0, cy0 - 8, cx0 + cw, cy0 + ch + 8), 14, fill=PANEL)
    inner_x, inner_w = cx0 + 16, cw - 32
    bw = inner_w / len(buckets)
    base_y = cy0 + ch - 4
    for k, b in enumerate(buckets):
        base = base_y
        for rule in legend:
            n = b.get(rule, 0)
            if n:
                hgt = (ch - 20) * n / peak
                d.rectangle((inner_x + k * bw + 3, base - hgt, inner_x + (k + 1) * bw - 3, base), fill=_rule_colour(rule, order))
                base -= hgt
    lx = cx0
    for rule in legend:
        d.rounded_rectangle((lx, cy0 + ch + 22, lx + 16, cy0 + ch + 38), 4, fill=_rule_colour(rule, order))
        d.text((lx + 24, cy0 + ch + 18), _rule_name(rule, labels), font=font(17), fill=MUTED)
        lx += 34 + d.textlength(_rule_name(rule, labels), font=font(17)) + 10
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


__all__ = ["render", "encode_jpeg", "W", "H"]
