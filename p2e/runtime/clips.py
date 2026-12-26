"""Alert clips: a short video around each alert, from `before_s` before it to `after_s` after.

Each camera keeps its last few seconds as JPEG frames (a few MB at most). When an alert fires, those frames
start a clip, the following frames are added until `after_s` has passed, and the clip is written to disk on a
background thread so analysis never waits for it. The file appears only when it is complete.

Format: H.264 MP4 when an `ffmpeg` program is on the PATH (plays everywhere, including iPhones), otherwise
VP8 WebM through OpenCV (plays in Chrome, Edge, Firefox and Android browsers, and recent Safari).
"""
from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("p2e.clips")


def default_format() -> str:
    return "mp4" if shutil.which("ffmpeg") else "webm"


@dataclass
class _Pending:
    name: str
    until: float
    frames: list = field(default_factory=list)  # (t, jpeg bytes)


class ClipRecorder:
    def __init__(self, out_dir: str | Path, before_s: float = 5.0, after_s: float = 5.0, fps: float = 5.0,
                 fmt: str | None = None, quality: int = 80, background: bool = True) -> None:
        self.out_dir = Path(out_dir)
        self.before_s, self.after_s, self.fps = before_s, after_s, fps
        self.fmt = fmt or default_format()
        self.quality = quality
        self._buf: deque = deque()
        self._pending: list[_Pending] = []
        self._next_t: float | None = None  # when the next kept frame is due
        self._lock = threading.Lock()
        self.written = self.failed = 0
        self._q: queue.Queue | None = None
        if background:
            self._q = queue.Queue()
            self._worker = threading.Thread(target=self._run, name="clips", daemon=True)
            self._worker.start()

    # -- frames in ----------------------------------------------------------------------------------------------
    def push(self, t: float, frame: np.ndarray) -> None:
        """Offer a frame seen at time `t` (seconds, any clock that only goes forward). Frames come in at most
        `fps` a second; the rest are skipped."""
        with self._lock:
            step = 1.0 / self.fps
            # Frames from the analysis loop arrive about `step` apart with some jitter, so a frame a little early
            # still counts; a faster source is thinned to `fps`.
            if self._next_t is not None and t < self._next_t - 0.25 * step:
                self._finish_due(t)
                return
            self._next_t = t + step if self._next_t is None or t > self._next_t + step else self._next_t + step
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                return
            item = (t, buf.tobytes())
            self._buf.append(item)
            while self._buf and self._buf[0][0] < t - self.before_s - 1e-6:
                self._buf.popleft()
            for p in self._pending:
                if t <= p.until + 1e-6:
                    p.frames.append(item)
            self._finish_due(t)

    def start(self, alert_id: str, t: float) -> str:
        """Begin the clip for an alert at time `t`; returns the file name it will have."""
        name = f"{alert_id}.{self.fmt}"
        with self._lock:
            frames = [f for f in self._buf if f[0] >= t - self.before_s - 1e-6]
            self._pending.append(_Pending(name, t + self.after_s, frames))
        return name

    def tick(self, now: float) -> None:
        """Write clips whose camera stopped sending frames well past their end."""
        with self._lock:
            due = [p for p in self._pending if now > p.until + 2.0]
            for p in due:
                self._pending.remove(p)
                self._submit(p)

    def flush(self) -> None:
        """Write every clip now with what it has (the engine is stopping)."""
        with self._lock:
            pending, self._pending = self._pending, []
            for p in pending:
                self._submit(p)

    def close(self) -> None:
        self.flush()
        if self._q is not None:
            self._q.put(None)
            self._worker.join(30)
            self._q = None

    # -- writing --------------------------------------------------------------------------------------------------
    def _finish_due(self, t: float) -> None:
        due = [p for p in self._pending if t >= p.until - 1e-6]
        for p in due:
            self._pending.remove(p)
            self._submit(p)

    def _submit(self, p: _Pending) -> None:
        if self._q is not None:
            self._q.put(p)
        else:
            self._write(p)

    def _run(self) -> None:
        while True:
            p = self._q.get()
            if p is None:
                return
            self._write(p)

    def _write(self, p: _Pending) -> None:
        if not p.frames:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        final = self.out_dir / p.name
        tmp = final.with_name(".part-" + p.name)
        frames = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for _, b in p.frames]
        h, w = frames[0].shape[:2]
        w2, h2 = w - w % 2, h - h % 2  # video encoders want even sizes
        try:
            if self.fmt == "mp4":
                # One thread, a fast preset and a lower priority: analysis comes first, the clip can wait a moment.
                nice = ["nice", "-n", "10"] if shutil.which("nice") else []
                proc = subprocess.Popen(nice + ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                         "-s", f"{w2}x{h2}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                         "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-crf", "26",
                                         "-movflags", "+faststart", "-f", "mp4", str(tmp)], stdin=subprocess.PIPE)
                for f in frames:
                    proc.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("ffmpeg failed")
            else:
                vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"VP80"), self.fps, (w2, h2))
                if not vw.isOpened():
                    raise RuntimeError("this OpenCV build cannot write WebM")
                for f in frames:
                    vw.write(np.ascontiguousarray(f[:h2, :w2]))
                vw.release()
            tmp.replace(final)
            self.written += 1
        except Exception:  # noqa: BLE001 - a clip that cannot be written must not stop alerts
            self.failed += 1
            tmp.unlink(missing_ok=True)
            log.exception("could not write alert clip %s", p.name)
