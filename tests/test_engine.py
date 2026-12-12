import os
"""End-to-end engine and HTTP service test with a synthetic camera and a fake detector.

No model weights are needed, so this runs in CI on any CPU.
"""
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from p2e import service
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig
from p2e.types import Detections


def make_video(path, frames=60, fps=15):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(frames):
        img = np.full((240, 320, 3), 90, np.uint8)
        x = 20 + i * 3
        cv2.rectangle(img, (x, 60), (x + 40, 200), (200, 200, 200), -1)  # a moving "person"
        w.write(img)
    w.release()


class FakeDetector:
    """Finds the bright rectangle as a person (class 0) and never a vest."""

    def __call__(self, frames, imgsz=None, conf=None):
        out = []
        for f in frames:
            mask = (f.mean(axis=2) > 150).astype(np.uint8)
            ys, xs = np.nonzero(mask)
            if len(xs) < 50:
                out.append(Detections.empty())
                continue
            box = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], np.float32)
            out.append(Detections(box, np.array([0.9], np.float32), np.array([0], np.int64)))
        return out


def test_engine_alerts_and_service(tmp_path):
    vid = tmp_path / "cam.mp4"
    make_video(vid)
    cfg = SiteConfig(spec="configs/construction_ppe.yaml", model="fake", alerts_dir=str(tmp_path / "alerts"),
                     cameras=[CameraConfig(id="gate", source=str(vid), rules=["no_vest"])],
                     analysis_fps=10, verify=True)
    eng = Engine(cfg, detector=FakeDetector()).start()
    try:
        deadline = time.time() + 15
        while time.time() < deadline and not eng.sink.recent:
            time.sleep(0.2)
        assert eng.sink.recent, "expected a no_vest alert"
        a = eng.sink.recent[0]
        assert a["rule"] == "no_vest" and a["camera_id"] == "gate"
        assert (tmp_path / "alerts" / "snapshots" / a["snapshot"]).is_file()
        assert (tmp_path / "alerts" / "alerts.jsonl").read_text().strip()

        service.detach_all()
        service.attach(eng)
        client = TestClient(service.app)
        assert client.get("/health").status_code == 200
        st = client.get("/status").json()
        assert st["cameras"][0]["analysed"] > 0
        assert 'p2e_camera_alerts{system="safety",camera="gate"}' in client.get("/metrics").text
        assert client.get(f"/snapshots/{a['snapshot']}").status_code == 200
        assert client.get("/snapshots/..%2F..%2Fetc%2Fpasswd").status_code == 404
        assert "Prompt2Edge" in client.get("/").text
        w = client.get("/wall.jpg")
        assert w.status_code == 200 and w.content[:2] == b"\xff\xd8"  # a JPEG of the operator screen
        st = client.get("/settings").json()
        assert st["model"] == "custom" and "no_vest" in [r["name"] for r in st["rules"]]
        assert client.post("/settings/model", json={"choice": "nonsense"}).status_code == 400
        reg = tmp_path / "registry" / "other" / "v1"
        (reg / "model").mkdir(parents=True)
        (reg / "card.json").write_text('{"classes": ["cat"], "test": {"map50": 0.5}, "created_utc": "2026-12-12", '
                                       '"speed_ms_per_image": 9}')
        os.environ["P2E_REGISTRY"] = str(tmp_path / "registry")
        try:
            keys = [m["key"] for m in client.get("/settings").json()["models"]]
            assert "other@v1" in keys
            assert client.post("/settings/model", json={"choice": "other@v1"}).status_code == 409  # other classes
        finally:
            del os.environ["P2E_REGISTRY"]
        hist = client.get("/alerts?rule=no_vest").json()
        assert hist and hist[0]["review"] == "open"
        aid = hist[0]["alert_id"]
        assert client.post(f"/alerts/{aid}/review", json={"review": "false_alarm"}).status_code == 200
        assert client.post(f"/alerts/{aid}/review", json={"review": "maybe"}).status_code == 400
        assert client.post("/alerts/nope/review", json={"review": "confirmed"}).status_code == 404
        assert client.get("/alerts?review=false_alarm").json()[0]["alert_id"] == aid
        assert client.get("/reviews").json()["overall"]["false_alarm"] == 1
        os.environ["P2E_TOKEN"] = "s3cret"
        try:
            assert client.get("/health").status_code == 200  # load balancers stay open
            assert client.get("/status").status_code == 401
            assert client.get("/status", headers={"Authorization": "Bearer s3cret"}).status_code == 200
            assert client.get("/?token=s3cret").status_code == 200
            assert client.get("/status").status_code == 200  # the cookie from ?token= now works
        finally:
            del os.environ["P2E_TOKEN"]
    finally:
        service.detach_all()
        eng.stop()


def test_stream_reconnects_after_bad_source(tmp_path):
    from p2e.runtime.streams import CameraStream

    s = CameraStream("x", str(tmp_path / "missing.mp4"), max_backoff_s=0.2).start()
    time.sleep(1.0)
    s.stop()
    assert s.stats.reconnects >= 2 and not s.stats.connected
