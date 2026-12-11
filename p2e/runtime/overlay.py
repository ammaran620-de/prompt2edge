"""Drawing used by the live dashboard and the demo renderer: people green while compliant,
red only while an alert raised by the engine is active. Items are thin boxes."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, YELLOW, ORANGE, GREY = (60, 200, 60), (40, 40, 230), (0, 210, 255), (0, 140, 255), (200, 200, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img: np.ndarray, text: str, x: int, y: int, color, k: float = 1.0) -> None:
    fs, th_ = 0.5 * k, max(1, int(round(k)))
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, th_)
    pad = int(3 * k)
    y = max(th + 2 * pad, y)
    cv2.rectangle(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
    cv2.putText(img, text, (x + pad, y - pad), FONT, fs, (255, 255, 255), th_, cv2.LINE_AA)


def draw(img: np.ndarray, class_names: list[str], tracks, alerting: dict[int, str]) -> np.ndarray:
    """`alerting` maps a person's track id to the rule(s) currently alerting for it."""
    k = max(1.0, img.shape[1] / 640)
    lw = max(2, int(round(2 * k)))
    for t in tracks:
        name = class_names[t.cls]
        x1, y1, x2, y2 = (int(v) for v in t.box)
        if name == "person":
            bad = alerting.get(t.track_id)
            color = RED if bad else GREEN
            cv2.rectangle(img, (x1, y1), (x2, y2), color, lw)
            label(img, ("ALERT " + bad.replace("_", " ")) if bad else "OK", x1, y1 - 2, color, k)
        elif name in ("helmet", "vest"):
            cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW if name == "helmet" else ORANGE, max(1, lw // 2))
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, lw)
            label(img, name, x1, y1 - 2, GREY, k)
    return img


def banner(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (20, 22, 26), -1)
    cv2.putText(img, text, (8, 17), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return img
