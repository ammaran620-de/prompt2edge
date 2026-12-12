"""Video wall: one 1920x1080 operator screen drawn from the live engine state.

Camera tiles with the annotated live view, a red frame on a camera that alerted in the last few seconds,
counters, the newest alerts with their snapshots, and a timeline of alerts per rule. Served as /wall.jpg
and /wall.mjpg, and used by scripts/record_wall.py to record the demo video. Everything shown comes from
Engine.status(), the camera states and the alert sink.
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

W, H = 1920, 1080
BG, PANEL, LINE = (13, 16, 20), (21, 26, 33), (35, 42, 53)
TEXT, MUTED = (232, 235, 240), (151, 160, 174)
OK, BAD, WARN, ACC = (95, 217, 154), (255, 107, 107), (242, 201, 76), (124, 196, 255)
RULE_COLOURS = {"no_helmet": (255, 107, 107), "no_vest": (255, 167, 72), "person_near_forklift": (186, 140, 255)}
RULE_NAMES = {"no_helmet": "No hard hat", "no_vest": "No vest", "person_near_forklift": "Near forklift"}


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ASSETS / "fonts" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def _rule_name(r: str) -> str:
    return RULE_NAMES.get(r, r.replace("_", " "))


def _paste_bgr(canvas: Image.Image, img: np.ndarray, box: tuple[int, int, int, int], cover: bool = False) -> None:
    """Fit (or cover) a BGR image into box = (x, y, w, h), letterboxed on the panel colour."""
    x, y, w, h = box
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih) if cover else min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if cover:
        ox, oy = (nw - w) // 2, (nh - h) // 2
        r = r[oy:oy + h, ox:ox + w]
        nw, nh = w, h
    tile = Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
    canvas.paste(tile, (x + (w - nw) // 2, y + (h - nh) // 2))


def _pill(d: ImageDraw.ImageDraw, x: int, y: int, text: str, fg, bg) -> int:
    f = font(17)
    tw = int(d.textlength(text, font=f))
    d.rounded_rectangle((x, y, x + tw + 24, y + 30), 15, fill=bg)
    d.text((x + 12, y + 5), text, font=f, fill=fg)
    return x + tw + 34


def _timeline(alerts: list[dict], now: float, span_s: int = 180, bucket_s: int = 10) -> list[dict[str, int]]:
    n = span_s // bucket_s
    out = [dict() for _ in range(n)]
    for a in alerts:
        try:
            t = datetime.fromisoformat(a["at_utc"]).timestamp()
        except (KeyError, ValueError):
            continue
        k = n - 1 - int((now - t) // bucket_s)
        if 0 <= k < n:
            out[k][a["rule"]] = out[k].get(a["rule"], 0) + 1
    return out


def render(engine, title: str = "Prompt2Edge", subtitle: str = "Site safety · live", now: float | None = None) -> np.ndarray:
    """Draw the wall for the engine's current state; returns a BGR image."""
    now = time.time() if now is None else now
    st = engine.status()
    cams = st["cameras"]
    alerts = list(reversed(engine.sink.recent[-200:]))  # newest first
    snap_dir = Path(engine.sink.out_dir) / "snapshots"

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # top bar
    d.rectangle((0, 0, W, 64), fill=(17, 21, 27))
    d.line((0, 64, W, 64), fill=LINE)
    d.text((24, 14), title, font=font(28, True), fill=TEXT)
    d.text((24 + d.textlength(title, font=font(28, True)) + 14, 22), subtitle, font=font(18), fill=MUTED)
    up = sum(1 for c in cams if c["connected"])
    x = 560
    x = _pill(d, x, 17, f"{up} of {len(cams)} cameras online", OK if up == len(cams) else BAD,
              (17, 48, 31) if up == len(cams) else (58, 23, 23))
    x = _pill(d, x, 17, "shadow mode · alerts logged, not sent" if st.get("shadow") else "live · alerts sent",
              WARN if st.get("shadow") else OK, (59, 50, 20) if st.get("shadow") else (17, 48, 31))
    x = _pill(d, x, 17, f"model {st.get('model', '')}", MUTED, LINE)
    clock = datetime.fromtimestamp(now, timezone.utc).strftime("%H:%M:%S UTC")
    d.text((W - 24 - d.textlength(clock, font=font(22, True)), 18), clock, font=font(22, True), fill=TEXT)

    # camera grid (2 x 2)
    gx, gy, tw, th, hdr, gap = 24, 84, 632, 356, 36, 16
    recent_cams = set()
    for a in alerts:
        try:
            if now - datetime.fromisoformat(a["at_utc"]).timestamp() <= 6:
                recent_cams.add(a["camera_id"])
        except ValueError:
            pass
    for i, c in enumerate(cams[:4]):
        cx = gx + (i % 2) * (tw + gap)
        cy = gy + (i // 2) * (th + hdr + gap)
        alerting = c["id"] in recent_cams
        d.rounded_rectangle((cx - 2, cy - 2, cx + tw + 2, cy + hdr + th + 2), 10, fill=PANEL,
                            outline=BAD if alerting else LINE, width=3 if alerting else 1)
        d.ellipse((cx + 12, cy + 13, cx + 24, cy + 25), fill=OK if c["connected"] else BAD)
        d.text((cx + 34, cy + 7), c.get("name") or c["id"], font=font(19, True), fill=TEXT)
        ppl = f"{c['people_now']} {'person' if c['people_now'] == 1 else 'people'}"
        right = f"{ppl} · {c['served_fps_10s']:.1f} fps · {c['alerts']} {'alert' if c['alerts'] == 1 else 'alerts'}"
        d.text((cx + tw - 12 - d.textlength(right, font=font(16)), cy + 10), right, font=font(16), fill=MUTED)
        frame = engine.cameras[c["id"]].live_frame
        vx, vy = cx, cy + hdr
        if frame is not None and c["connected"]:
            _paste_bgr(img, frame, (vx, vy, tw, th))
        else:
            d.rectangle((vx, vy, vx + tw, vy + th), fill=(0, 0, 0))
            msg = "Camera offline · reconnecting" if not c["connected"] else "Starting…"
            d.text((vx + tw / 2 - d.textlength(msg, font=font(22)) / 2, vy + th / 2 - 12), msg, font=font(22),
                   fill=BAD if not c["connected"] else MUTED)
        if alerting:
            d.rounded_rectangle((vx + 10, vy + th - 44, vx + 230, vy + th - 10), 8, fill=(190, 40, 40))
            d.text((vx + 22, vy + th - 39), "VIOLATION", font=font(20, True), fill=(255, 255, 255))

    # per-camera table under the grid
    ty = gy + 2 * (th + hdr + gap) + 4
    d.rounded_rectangle((gx - 2, ty, gx + 2 * tw + gap + 2, H - 20), 10, fill=PANEL, outline=LINE)
    cols = [("Camera", 24), ("Status", 380), ("Checked", 520), ("Delay p95", 660), ("People", 820), ("Reconnects", 940),
            ("Alerts", 1110)]
    for name, ox in cols:
        d.text((gx + ox, ty + 10), name, font=font(15, True), fill=MUTED)
    for r, c in enumerate(cams[:4]):
        ry = ty + 36 + r * 28
        vals = [c.get("name") or c["id"], "online" if c["connected"] else "OFFLINE", f"{c['served_fps_10s']:.1f} fps",
                f"{c['latency_ms_p95']:.0f} ms", str(c["people_now"]), str(c["reconnects"]), str(c["alerts"])]
        for (name, ox), v in zip(cols, vals):
            colour = (OK if c["connected"] else BAD) if name == "Status" else (BAD if name == "Alerts" and c["alerts"] else TEXT)
            d.text((gx + ox, ry), v, font=font(16), fill=colour)

    # right panel
    px, pw = 1320, 576
    d.rounded_rectangle((px, 84, px + pw, H - 20), 12, fill=PANEL, outline=LINE)
    by_rule: dict[str, int] = {}
    for a in engine.sink.recent:
        by_rule[a["rule"]] = by_rule.get(a["rule"], 0) + 1
    kpis = [(str(sum(c["alerts"] for c in cams)), "alerts since start", BAD),
            (str(by_rule.get("no_helmet", 0)), "no hard hat", RULE_COLOURS["no_helmet"]),
            (str(by_rule.get("no_vest", 0)), "no vest", RULE_COLOURS["no_vest"]),
            (f"{st.get('verifier_rejected', 0)} of {st.get('verifier_checked', 0)}", "stopped by the second look", ACC)]
    for k, (v, label, colour) in enumerate(kpis):
        kx = px + 16 + (k % 2) * 280
        ky = 100 + (k // 2) * 96
        d.rounded_rectangle((kx, ky, kx + 264, ky + 84), 10, fill=(27, 33, 42))
        d.text((kx + 14, ky + 8), v, font=font(32, True), fill=colour)
        d.text((kx + 14, ky + 54), label, font=font(15), fill=MUTED)

    d.text((px + 16, 302), "Latest alerts", font=font(20, True), fill=TEXT)
    fy = 336
    if not alerts:
        d.text((px + 16, fy + 8), "No alerts yet.", font=font(17), fill=MUTED)
    for a in alerts[:5]:
        d.rounded_rectangle((px + 16, fy, px + pw - 16, fy + 92), 8, fill=(27, 33, 42))
        sp = snap_dir / a.get("snapshot", "")
        thumb = cv2.imread(str(sp)) if sp.is_file() else None
        if thumb is not None:
            # crop around the alerted person so the reason is visible in a small thumbnail
            x1, y1, x2, y2 = (int(v) for v in a.get("box", [0, 0, thumb.shape[1], thumb.shape[0]]))
            bw, bh = x2 - x1, y2 - y1
            cxm, cym = (x1 + x2) / 2, (y1 + y2) / 2
            half_h = max(bh * 0.9, 60)
            half_w = half_h * 16 / 9
            xa, xb = int(max(0, cxm - half_w)), int(min(thumb.shape[1], cxm + half_w))
            ya, yb = int(max(0, cym - half_h)), int(min(thumb.shape[0], cym + half_h))
            crop = thumb[ya:yb, xa:xb] if xb > xa and yb > ya else thumb
            _paste_bgr(img, crop, (px + 24, fy + 8, 136, 76), cover=True)
        colour = RULE_COLOURS.get(a["rule"], BAD)
        d.text((px + 176, fy + 10), _rule_name(a["rule"]), font=font(19, True), fill=colour)
        cam_name = next((c.get("name") for c in cams if c["id"] == a["camera_id"]), a["camera_id"])
        d.text((px + 176, fy + 38), f"{cam_name} · person #{a.get('track_id', '?')}", font=font(15), fill=TEXT)
        when = a.get("at_utc", "")[11:19] + " UTC" + (" · shadow" if a.get("shadow") else "")
        d.text((px + 176, fy + 62), when, font=font(14), fill=MUTED)
        fy += 100

    # timeline
    ty2 = H - 20 - 190
    d.text((px + 16, ty2), "Alerts in the last 3 minutes", font=font(18, True), fill=TEXT)
    buckets = _timeline(engine.sink.recent, now)
    peak = max([sum(b.values()) for b in buckets] + [1])
    cx0, cy0, cw, ch = px + 24, ty2 + 34, pw - 48, 110
    d.line((cx0, cy0 + ch, cx0 + cw, cy0 + ch), fill=LINE)
    bw_ = cw / len(buckets)
    for k, b in enumerate(buckets):
        base = cy0 + ch
        for rule in ("no_helmet", "no_vest", "person_near_forklift"):
            n = b.get(rule, 0)
            if not n:
                continue
            hgt = ch * n / peak
            d.rectangle((cx0 + k * bw_ + 2, base - hgt, cx0 + (k + 1) * bw_ - 2, base), fill=RULE_COLOURS[rule])
            base -= hgt
    d.text((cx0, cy0 + ch + 6), "-3 min", font=font(13), fill=MUTED)
    d.text((cx0 + cw - d.textlength("now", font=font(13)), cy0 + ch + 6), "now", font=font(13), fill=MUTED)
    lx = cx0 + 80
    for rule in ("no_helmet", "no_vest", "person_near_forklift"):
        d.rectangle((lx, cy0 + ch + 9, lx + 12, cy0 + ch + 21), fill=RULE_COLOURS[rule])
        d.text((lx + 18, cy0 + ch + 6), _rule_name(rule), font=font(13), fill=MUTED)
        lx += 130
    d.text((cx0 + cw - d.textlength(f"max {peak} per 10 s", font=font(12)), ty2 + 6), f"max {peak} per 10 s",
           font=font(12), fill=MUTED)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


__all__ = ["render", "encode_jpeg", "W", "H"]
