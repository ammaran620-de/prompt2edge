"""Alert clips: each alert keeps a short video from 5 s before to 5 s after it.

Frames are solid grey with a brightness that encodes their time (10 per second), so a decoded clip shows which
moments it holds. Video compression blurs the value a little, hence the tolerance.
"""
import sqlite3

import cv2
import numpy as np
import pytest

from p2e.config import load_spec
from p2e.runtime.clips import ClipRecorder
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig
from p2e.runtime.streams import FramePacket
from p2e.types import Detections

SPEC = "configs/construction_ppe.yaml"
FPS = 5


def frame_at(t: float) -> np.ndarray:
    return np.full((180, 320, 3), int(round(t * 10)), np.uint8)


def decoded(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(float(f.mean()) / 10)  # back to seconds


def feed(rec, start, stop, alert_at=()):
    names = []
    for i in range(int(start * FPS), int(stop * FPS) + 1):
        t = i / FPS
        rec.push(t, frame_at(t))
        if any(abs(t - a) < 1e-6 for a in alert_at):
            names.append(rec.start(f"a{len(names)}", t))
    return names


@pytest.mark.parametrize("fmt", ["webm", pytest.param("mp4", marks=pytest.mark.skipif(
    __import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed"))])
def test_clip_holds_five_seconds_before_and_after(tmp_path, fmt):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt=fmt, background=False)
    [name] = feed(rec, 0, 20, alert_at=[10.0])
    times = decoded(tmp_path / name)
    assert name.endswith("." + fmt)
    assert abs(len(times) - 51) <= 1                  # 10 s at 5 frames a second
    assert times[0] == pytest.approx(5.0, abs=0.6)    # starts 5 s before the alert
    assert times[-1] == pytest.approx(15.0, abs=0.6)  # ends 5 s after it


def test_clip_is_not_written_before_the_after_part_is_in(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    [name] = feed(rec, 0, 12, alert_at=[10.0])
    assert not (tmp_path / name).exists()
    feed(rec, 12.2, 15)
    assert (tmp_path / name).exists()


def test_alert_soon_after_start_keeps_what_there_is(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    [name] = feed(rec, 0, 10, alert_at=[2.0])
    times = decoded(tmp_path / name)
    assert times[0] == pytest.approx(0.0, abs=0.6)
    assert times[-1] == pytest.approx(7.0, abs=0.6)


def test_two_alerts_close_together_get_their_own_clips(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    a, b = feed(rec, 0, 20, alert_at=[8.0, 9.0])
    assert a != b
    assert decoded(tmp_path / a)[0] == pytest.approx(3.0, abs=0.6)
    assert decoded(tmp_path / b)[0] == pytest.approx(4.0, abs=0.6)


def test_faster_frames_are_thinned_to_the_clip_rate(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    for i in range(0, 15 * 20 + 1):  # a 20 fps source
        t = i / 20
        rec.push(t, frame_at(t))
        if i == 10 * 20:
            name = rec.start("x", t)
    assert abs(len(decoded(tmp_path / name)) - 51) <= 2


def test_jittery_frames_from_the_analysis_loop_are_all_kept(tmp_path):
    """The engine hands over frames about 0.2 s apart, some a few ms early. None of them may be dropped."""
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    rng = np.random.default_rng(0)
    name = None
    for i in range(0, 15 * FPS + 1):
        t = i / FPS + float(rng.uniform(-0.02, 0.02))
        rec.push(t, frame_at(i / FPS))
        if i == 10 * FPS:
            name = rec.start("j", t)
    rec.flush()  # the last frame may land a few ms before the clip's end
    assert abs(len(decoded(tmp_path / name)) - 51) <= 1


def test_flush_writes_clips_cut_short_by_a_stop(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    [name] = feed(rec, 0, 11, alert_at=[10.0])
    rec.flush()
    assert decoded(tmp_path / name)[-1] == pytest.approx(11.0, abs=0.6)


def test_camera_that_stops_sending_still_gets_its_clip(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=5, after_s=5, fps=FPS, fmt="webm", background=False)
    [name] = feed(rec, 0, 11, alert_at=[10.0])
    rec.tick(14.0)
    assert not (tmp_path / name).exists()
    rec.tick(17.5)  # no new frame for well past the end: write what there is
    assert (tmp_path / name).exists()


def test_background_writer_finishes(tmp_path):
    rec = ClipRecorder(tmp_path, before_s=1, after_s=1, fps=FPS, fmt="webm", background=True)
    [name] = feed(rec, 0, 4, alert_at=[2.0])
    rec.close()
    assert len(decoded(tmp_path / name)) >= 9


# -- engine, store and dashboard ------------------------------------------------------------------------------

ZONE = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]


def person_in_zone(frames, **kw):
    spec = load_spec(SPEC)
    det = Detections(np.array([[60, 40, 100, 160]], np.float32), np.array([0.9], np.float32),
                     np.array([spec.index("person")], np.int64))
    return [det for _ in frames]


def run_engine(tmp_path, seconds=14.0, clips=True):
    cfg = SiteConfig(spec=SPEC, model="fake", alerts_dir=str(tmp_path / "alerts"), verify=False, motion=False,
                     alert_clips=clips, cameras=[CameraConfig(id="dock", source="none.mp4", rules=["restricted_area"],
                                                              zones={"restricted_area": ZONE})])
    eng = Engine(cfg, detector=person_in_zone)
    cam = eng.cameras["dock"]
    for i in range(int(seconds * FPS) + 1):
        t = 100.0 + i / FPS
        frame = frame_at(i / FPS)
        eng._process([(cam, FramePacket(camera_id="dock", frame=frame, seq=i, captured_at=t))])
    if eng.clips.get("dock"):
        eng.clips["dock"].close()
    return eng


def test_engine_saves_a_clip_with_the_alert(tmp_path):
    eng = run_engine(tmp_path)
    alerts = eng.sink.store.query()
    assert len(alerts) == 1 and alerts[0]["clip"]
    clip = tmp_path / "alerts" / "clips" / alerts[0]["clip"]
    times = decoded(clip)
    assert len(times) >= 30            # the alert fires after 5 of 8 frames, so about 1 s before it plus 5 s after
    assert times[-1] - times[0] >= 5.0


def test_clips_can_be_turned_off(tmp_path):
    eng = run_engine(tmp_path, clips=False)
    [a] = eng.sink.store.query()
    assert a["clip"] in (None, "")
    assert not (tmp_path / "alerts" / "clips").exists() or not any((tmp_path / "alerts" / "clips").iterdir())


def test_old_alert_history_without_clip_column_still_opens(tmp_path):
    db = tmp_path / "alerts.db"
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE alerts (alert_id TEXT PRIMARY KEY, camera_id TEXT, rule TEXT, track_id INTEGER, box TEXT,
                   score REAL, at_utc TEXT, snapshot TEXT, verified INTEGER, shadow INTEGER, review TEXT DEFAULT 'open',
                   reviewed_at TEXT)""")
    con.execute("INSERT INTO alerts VALUES ('old','dock','no_vest',1,'1,2,3,4',0.9,'2026-01-01T00:00:00+00:00',"
                "'s.jpg',1,0,'open',NULL)")
    con.commit()
    con.close()
    from p2e.runtime.store import AlertStore
    store = AlertStore(db)
    [old] = store.query()
    assert old["alert_id"] == "old" and old["clip"] is None
    store.add({"alert_id": "new", "camera_id": "dock", "rule": "no_vest", "track_id": 2, "box": [1, 2, 3, 4],
               "score": 0.9, "at_utc": "2026-01-02T00:00:00+00:00", "snapshot": "t.jpg", "verified": True,
               "clip": "new.webm"})
    assert store.query()[0]["clip"] == "new.webm"


def test_dashboard_serves_clips_and_refuses_other_paths(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from p2e import service
    monkeypatch.delenv("P2E_TOKEN", raising=False)
    eng = run_engine(tmp_path)
    service.detach_all()
    service.attach(eng)
    try:
        client = TestClient(service.app)
        [a] = client.get("/alerts").json()[:1]
        r = client.get("/clips/" + a["clip"])
        assert r.status_code == 200 and r.headers["content-type"] in ("video/webm", "video/mp4")
        assert client.get("/clips/..%2Falerts.db").status_code == 404
        assert client.get("/clips/nope.webm").status_code == 404
        page = client.get("/").text
        assert "/clips/" in page   # the alert list links each clip
    finally:
        service.detach_all()
