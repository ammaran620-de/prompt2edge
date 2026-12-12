"""Drawing used by the live dashboard and the demo renderer: people cream while compliant, amber while
gear is not seen and the rule is still checking, red only while an alert raised by the engine is active. Hard hats and vests are thin sand boxes."""
from __future__ import annotations

import cv2
import numpy as np

# BGR. Charcoal-and-cream palette: cream = compliant, red = active alert, sand = protective gear.
CREAM, RED, SAND, GREY, CHARCOAL = (216, 234, 242), (77, 72, 229), (130, 178, 212), (170, 178, 186), (28, 27, 25)
AMBER = (58, 163, 224)  # gear not seen yet, rule still checking (no alert until it holds and passes the second look)
CLASS_COLOURS = [(130, 178, 212), (216, 234, 242), (200, 150, 190), (58, 163, 224)]  # BGR: sand, cream, plum, amber
RULE_TEXT = {"no_helmet": "NO HARD HAT", "no_vest": "NO VEST", "person_near_forklift": "NEAR FORKLIFT"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img: np.ndarray, text: str, x: int, y: int, color, k: float = 1.0, fg=(255, 255, 255)) -> None:
    fs, th_ = 0.62 * k, max(1, int(round(1.4 * k)))
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, th_)
    pad = int(3 * k)
    y = max(th + 2 * pad, y)
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))  # keep the label inside the frame
    cv2.rectangle(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
    cv2.putText(img, text, (x + pad, y - pad), FONT, fs, fg, th_, cv2.LINE_AA)


def draw(img: np.ndarray, class_names: list[str], tracks, alerting: dict[int, str],
         min_height: float = 0.0) -> np.ndarray:
    """`alerting` maps a person's track id to the rule(s) currently alerting for it. People shorter than
    `min_height` of the frame are drawn in grey as too far to judge."""
    k = max(1.0, img.shape[1] / 640)
    lw = max(2, int(round(2 * k)))
    from p2e.runtime.rules import has_item
    helmets = [u.box for u in tracks if class_names[u.cls] == "helmet"]
    vests = [u.box for u in tracks if class_names[u.cls] == "vest"]
    for t in sorted(tracks, key=lambda t: class_names[t.cls] == "person"):  # people last, so their labels stay on top
        name = class_names[t.cls]
        x1, y1, x2, y2 = (int(v) for v in t.box)
        if name == "person":
            bad = alerting.get(t.track_id)
            if not bad and min_height > 0 and (y2 - y1) < min_height * img.shape[0]:
                cv2.rectangle(img, (x1, y1), (x2, y2), GREY, max(1, lw // 2))
                label(img, "TOO FAR", x1, y1 - 2, GREY, k)
                continue
            missing = not (has_item(t.box, helmets, "top", 0.2) and has_item(t.box, vests, "torso", 0.2))
            color = RED if bad else AMBER if missing else CREAM
            cv2.rectangle(img, (x1, y1), (x2, y2), color, lw)
            if bad:
                text = " + ".join(RULE_TEXT.get(r.strip(), r.strip().replace("_", " ").upper()) for r in bad.split("+"))
            else:
                text = "CHECKING" if missing else "OK"
            label(img, text, x1, y1 - 2, color, k, fg=(255, 255, 255) if bad else CHARCOAL)
        elif name in ("helmet", "vest"):
            cv2.rectangle(img, (x1, y1), (x2, y2), SAND, max(1, lw // 2))
        elif name == "forklift":
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, lw)
            label(img, name, x1, y1 - 2, GREY, k)
        else:  # classes of other systems (animals, vehicles...): one colour per class, filled label while it is an event
            color = CLASS_COLOURS[t.cls % len(CLASS_COLOURS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, lw + (1 if alerting.get(t.track_id) else 0))
            label(img, name.upper(), x1, y1 - 2, color, k, fg=CHARCOAL)
    return img


def banner(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (20, 22, 26), -1)
    cv2.putText(img, text, (8, 17), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return img
