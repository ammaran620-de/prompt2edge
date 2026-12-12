"""The second system on the dashboard toggle: a model built by `p2e build`, run by the same engine."""
import time

import numpy as np
from fastapi.testclient import TestClient

from p2e import service, showcase
from p2e.runtime.engine import CameraConfig, Engine, SiteConfig
from p2e.config import RuleSpec
from p2e.runtime.rules import violates
from p2e.runtime.wall import render

from test_engine import FakeDetector, make_video


def test_presence_rule_fires_on_any_track():
    r = RuleSpec(name="zebra_seen", kind="presence", params={"subject": "zebra"})
    assert violates(r, None, None, [], (640, 360)) is True


def test_showcase_runs_next_to_the_site_and_the_toggle_switches(tmp_path):
    got = showcase.start(analysis_fps=4.0)
    assert got is not None, "bundled wildlife showcase missing"
    wild, card = got
    vid = tmp_path / "cam.mp4"
    make_video(vid)
    site = Engine(SiteConfig(spec="configs/construction_ppe.yaml", model="fake", alerts_dir=str(tmp_path / "alerts"),
                             cameras=[CameraConfig(id="gate", source=str(vid))], analysis_fps=10, verify=False),
                  detector=FakeDetector()).start()
    try:
        deadline = time.time() + 40
        while time.time() < deadline and not wild.sink.recent:
            time.sleep(0.3)
        assert wild.sink.recent, "expected a sighting from the wildlife feeds"
        assert wild.sink.recent[0]["rule"].endswith("_seen")

        service.detach_all()
        service.attach(site)
        key = service.attach_showcase(wild, card)
        assert key == "wildlife"
        c = TestClient(service.app)
        systems = c.get("/systems").json()
        assert [s["key"] for s in systems] == ["safety", "wildlife"]
        assert systems[1]["title"] == "Wildlife cameras" and systems[1]["built"]
        assert abs(systems[1]["accuracy"]["map50"] - 0.9701) < 1e-6 and systems[1]["accuracy"]["test_images"] == 216
        assert c.get("/status").json()["system"] == "safety"
        st = c.get("/status?system=wildlife").json()
        assert st["display"]["event"] == "sighting" and len(st["cameras"]) == 4
        assert c.get("/status?system=nope").status_code == 404
        assert c.get("/card?system=wildlife").json()["test_int8"]["map50"] == 0.9701
        assert c.get("/card").status_code == 404  # the site system has no build card
        assert c.get("/alerts?system=wildlife").json()
        assert c.get("/settings?system=wildlife").json()["model"] == "running"
        for sysname in ("safety", "wildlife"):
            w = c.get(f"/wall.jpg?system={sysname}")
            assert w.status_code == 200 and w.content[:2] == b"\xff\xd8"
        m = c.get("/metrics").text
        assert 'system="wildlife",camera="feed-1"' in m and 'system="safety",camera="gate"' in m
        assert c.get("/health").json()["systems"] == ["safety", "wildlife"]
        img = render(wild, views=[("Site safety", False), ("Wildlife cameras", True)], note="Test accuracy")
        assert img.shape == (1080, 1920, 3) and img.std() > 5
        assert np.asarray(img).dtype == np.uint8
    finally:
        service.detach_all()
        wild.stop()
        site.stop()


def test_time_zone_for_the_dashboard(monkeypatch):
    from datetime import datetime, timezone

    from p2e.timezones import resolve, zone
    from p2e.runtime.wall import _local
    assert zone("Nowhere/Nope") is timezone.utc and zone(None) is timezone.utc
    assert datetime(2026, 12, 12, tzinfo=timezone.utc).astimezone(zone("Asia/Karachi")).hour == 5
    assert _local({"at_utc": "2026-12-12T10:31:22+00:00"}, zone("Asia/Karachi")) == "15:31:22 PKT"
    monkeypatch.setenv("P2E_TZ", "Asia/Karachi")
    assert resolve("") == "Asia/Karachi" and resolve("Europe/London") == "Europe/London"
