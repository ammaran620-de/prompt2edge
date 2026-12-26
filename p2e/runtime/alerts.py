"""Alert output: SQLite history, JSON Lines log, annotated snapshot, optional webhook.

Webhook delivery runs on its own thread with a bounded queue and retries, so a
slow or dead receiver can never stall video analysis.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from p2e.runtime.store import AlertStore

log = logging.getLogger("p2e.alerts")


@dataclass
class Alert:
    alert_id: str
    camera_id: str
    rule: str
    track_id: int
    box: list[float]
    score: float
    at_utc: str
    snapshot: str
    verified: bool
    clip: str | None = None  # video from a few seconds before to a few after, written once complete


class AlertSink:
    def __init__(self, out_dir: str | Path, webhook_url: str | None = None, max_queue: int = 500,
                 timeout_s: float = 5.0, retries: int = 3, shadow: bool = False) -> None:
        # shadow mode: alerts are logged and kept for review but never sent, so a new site can be
        # checked on its own footage before anyone is paged.
        self.shadow = shadow
        self.out_dir = Path(out_dir)
        (self.out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "alerts.jsonl"
        self.store = AlertStore(self.out_dir / "alerts.db")
        self.webhook_url = webhook_url
        self.timeout_s, self.retries = timeout_s, retries
        self.recent: list[dict] = []  # this run; the full history is in self.store
        self.sent = self.failed = self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._lock = threading.Lock()
        if webhook_url and not shadow:
            threading.Thread(target=self._deliver, name="webhook", daemon=True).start()

    def emit(self, camera_id: str, rule: str, track_id: int, box: np.ndarray, score: float,
             frame: np.ndarray, verified: bool, text: str | None = None,
             colour: tuple[int, int, int] | None = None, fg: tuple[int, int, int] = (255, 255, 255),
             zones: list | None = None, clip_for=None) -> Alert:
        """Record one alert. The snapshot is the frame with the subject boxed and labelled in the live-view style.

        `clip_for(alert_id)` starts the alert's clip and returns its file name (see p2e.runtime.clips)."""
        from p2e.runtime.overlay import RED, RULE_TEXT, draw_zones, label
        alert_id = uuid.uuid4().hex[:12]
        snap = self.out_dir / "snapshots" / f"{camera_id}_{alert_id}.jpg"
        img = draw_zones(frame.copy(), zones or [])
        x1, y1, x2, y2 = (int(v) for v in box)
        colour = colour or RED
        k = max(1.0, img.shape[1] / 640)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, max(2, int(round(3 * k))))
        label(img, text or RULE_TEXT.get(rule, rule.replace("_", " ").upper()), x1, y1 - 2, colour, k, fg=fg)
        cv2.imwrite(str(snap), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        a = Alert(alert_id, camera_id, rule, int(track_id), [round(float(v), 1) for v in box], round(float(score), 3),
                  datetime.now(timezone.utc).isoformat(timespec="seconds"), snap.name, verified,
                  clip_for(alert_id) if clip_for else None)
        rec = asdict(a)
        rec["shadow"] = self.shadow
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.recent = (self.recent + [rec])[-200:]
        self.store.add(rec)
        if self.webhook_url and not self.shadow:
            try:
                self._q.put_nowait(rec)
            except queue.Full:
                self.dropped += 1
        return a

    def _deliver(self) -> None:
        import requests

        while True:
            rec = self._q.get()
            for attempt in range(self.retries + 1):
                try:
                    r = requests.post(self.webhook_url, json=rec, timeout=self.timeout_s)
                    if r.status_code < 500:
                        self.sent += int(r.ok)
                        self.failed += int(not r.ok)
                        break
                except Exception as e:  # noqa: BLE001
                    log.warning("webhook failed (%s), attempt %d", e, attempt + 1)
                time.sleep(min(2 ** attempt, 10))
            else:
                self.failed += 1
