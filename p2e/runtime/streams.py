"""Camera readers: one thread per camera, latest frame wins, automatic reconnect.

Analytics must never fall behind live video, so each reader keeps only the
newest frame. If the engine is slower than the camera, old frames are dropped
(and counted) instead of queuing up and adding delay.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger("p2e.streams")



def redact(source: str) -> str:
    """rtsp://user:pass@host/... -> rtsp://***@host/...: camera passwords never reach logs or /status."""
    import re
    return re.sub(r"(?<=://)[^/@\s]+@", "***@", source)

@dataclass
class FramePacket:
    camera_id: str
    frame: np.ndarray
    seq: int
    captured_at: float  # time.monotonic() when the frame was read


@dataclass
class StreamStats:
    frames_read: int = 0
    frames_dropped: int = 0
    reconnects: int = 0
    last_error: str = ""
    connected: bool = False
    last_frame_at: float = 0.0
    fps_measured: float = 0.0
    _window: list = field(default_factory=list, repr=False)


class CameraStream:
    """Reads one source: a file path (looped, paced to real time), RTSP/HTTP URL, or webcam index."""

    def __init__(self, camera_id: str, source: str, loop_files: bool = True, realtime_files: bool = True,
                 max_backoff_s: float = 30.0, open_timeout_ms: int = 8000) -> None:
        self.camera_id = camera_id
        self.source = source
        self.is_file = not (source.startswith(("rtsp://", "rtsps://", "http://", "https://")) or source.isdigit())
        self.loop_files = loop_files
        self.realtime_files = realtime_files
        self.max_backoff_s = max_backoff_s
        self.open_timeout_ms = open_timeout_ms
        self.stats = StreamStats()
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._consumed_seq = -1
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cam-{camera_id}", daemon=True)

    # -- public API ---------------------------------------------------------
    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def latest(self) -> FramePacket | None:
        """Newest unseen frame, or None if nothing new arrived since the last call."""
        with self._lock:
            pkt = self._latest
            if pkt is None or pkt.seq == self._consumed_seq:
                return None
            if self._consumed_seq >= 0:
                self.stats.frames_dropped += max(0, pkt.seq - self._consumed_seq - 1)
            self._consumed_seq = pkt.seq
            return pkt

    # -- internals ------------------------------------------------------------
    def _open(self):
        src = int(self.source) if self.source.isdigit() else self.source
        if isinstance(src, str) and not self.is_file:
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms,
                                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.open_timeout_ms])
        else:
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            raise ConnectionError(f"cannot open {redact(self.source)}")
        return cap

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            try:
                cap = self._open()
            except Exception as e:  # noqa: BLE001 - any open failure triggers a retry
                self.stats.connected = False
                self.stats.last_error = str(e)
                log.warning("camera %s: %s; retry in %.1fs", self.camera_id, e, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, self.max_backoff_s)
                self.stats.reconnects += 1
                continue
            self.stats.connected = True
            backoff = 0.5
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            period = 1.0 / fps if (self.is_file and self.realtime_files and fps > 0) else 0.0
            next_t = time.monotonic()
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.is_file and self.loop_files:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                        if not ok or frame is None:
                            raise ConnectionError("stream ended or read failed")
                    now = time.monotonic()
                    self._publish(frame, now)
                    if period:
                        next_t += period
                        delay = next_t - time.monotonic()
                        if delay > 0:
                            self._stop.wait(delay)
                        else:
                            next_t = time.monotonic()
            except Exception as e:  # noqa: BLE001
                self.stats.last_error = str(e)
                self.stats.connected = False
                self.stats.reconnects += 1
                log.warning("camera %s lost: %s", self.camera_id, e)
            finally:
                cap.release()
            self._stop.wait(backoff)

    def _publish(self, frame: np.ndarray, now: float) -> None:
        with self._lock:
            self._latest = FramePacket(self.camera_id, frame, self._seq, now)
            self._seq += 1
        s = self.stats
        s.frames_read += 1
        s.last_frame_at = now
        s._window.append(now)
        while s._window and now - s._window[0] > 2.0:
            s._window.pop(0)
        if len(s._window) > 1:
            s.fps_measured = (len(s._window) - 1) / max(s._window[-1] - s._window[0], 1e-6)
