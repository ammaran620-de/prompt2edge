import numpy as np
import pytest

from p2e.config import RuleSpec, load_spec
from p2e.metrics import detection_metrics
from p2e.runtime.motion import MotionGate
from p2e.runtime.rules import RuleEngine, has_item, point_in_polygon
from p2e.runtime.tracker import IouTracker, Track

SPEC = "configs/construction_ppe.yaml"


def test_map_perfect_and_empty():
    gt = [(np.array([[10, 10, 50, 80]], np.float32), np.array([0]))]
    perfect = [(gt[0][0].copy(), np.array([0.9], np.float32), np.array([0]))]
    nothing = [(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))]
    assert detection_metrics(gt, perfect, ["person"])["map50"] == 1.0
    assert detection_metrics(gt, nothing, ["person"])["map50"] == 0.0


def test_map_penalises_false_positive_ranked_first():
    gt = [(np.array([[10, 10, 50, 80]], np.float32), np.array([0]))]
    pred = [(np.array([[200, 200, 240, 260], [10, 10, 50, 80]], np.float32), np.array([0.9, 0.5], np.float32),
             np.array([0, 0]))]
    m = detection_metrics(gt, pred, ["person"])["map50"]
    assert 0.0 < m < 1.0


def test_has_item_by_region():
    person = np.array([100, 100, 200, 400], np.float32)
    helmet = np.array([120, 95, 180, 150], np.float32)
    vest = np.array([105, 180, 195, 280], np.float32)
    assert has_item(person, [helmet], "top", 0.3)
    assert not has_item(person, [vest], "top", 0.3)
    assert has_item(person, [vest], "torso", 0.3)


def test_point_in_polygon():
    sq = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]
    assert point_in_polygon(0.3, 0.3, sq)
    assert not point_in_polygon(0.7, 0.3, sq)


def test_rule_debounce_and_cooldown():
    spec = load_spec(SPEC)
    rule = RuleSpec("no_vest", "missing_item", {"subject": "person", "item": "vest", "region": "torso",
                                                 "min_overlap": 0.3}, min_frames=3, window=4, cooldown_s=10)
    eng = RuleEngine(spec, [rule])
    person = Track(1, spec.index("person"), np.array([0, 0, 100, 300], np.float32), 0.9)
    fired = [len(eng.update([person], (640, 480), now=float(t))) for t in range(6)]
    assert fired == [0, 0, 1, 0, 0, 0]  # alert on 3rd frame, then cooldown
    assert len(eng.update([person], (640, 480), now=20.0)) == 1


def test_tracker_keeps_id():
    tr = IouTracker(min_hits=1)
    a = tr.update(np.array([[0, 0, 10, 10]], np.float32), np.array([0.9]), np.array([0]))
    b = tr.update(np.array([[1, 1, 11, 11]], np.float32), np.array([0.9]), np.array([0]))
    assert a[0].track_id == b[0].track_id


def test_motion_gate_skips_static_scene():
    gate = MotionGate(keepalive_s=100)
    frame = np.full((360, 640, 3), 120, np.uint8)
    assert gate.should_run(frame, False, now=0.0)       # first frame always runs
    assert not gate.should_run(frame, False, now=0.2)   # nothing changed
    moved = frame.copy()
    moved[100:200, 100:200] = 255
    assert gate.should_run(moved, False, now=0.4)       # something moved
    assert gate.should_run(frame, True, now=0.6)        # active tracks force a run
    assert gate.should_run(frame, False, now=200.0)     # keep-alive


def test_spec_rejects_unknown_class(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nclasses: [{name: person}]\nrules: [{name: r, kind: missing_item, "
                   "params: {subject: person, item: vest}}]\n")
    with pytest.raises(ValueError):
        load_spec(bad)


def test_shadow_mode_logs_but_never_queues(tmp_path):
    import json

    import numpy as np

    from p2e.runtime.alerts import AlertSink
    sink = AlertSink(tmp_path, webhook_url="http://127.0.0.1:9/never", shadow=True)
    frame = np.zeros((64, 64, 3), np.uint8)
    sink.emit("cam", "no_vest", 1, np.array([1, 1, 20, 40]), 0.9, frame, verified=True)
    rec = json.loads((tmp_path / "alerts.jsonl").read_text().splitlines()[0])
    assert rec["shadow"] is True
    assert sink._q.qsize() == 0 and sink.sent == 0


def test_reject_allows_quick_retry_and_small_people_skipped():
    spec = load_spec(SPEC)
    rule = RuleSpec("no_vest", "missing_item", {"subject": "person", "item": "vest", "region": "torso",
                                                 "min_overlap": 0.3}, min_frames=2, window=3, cooldown_s=30)
    eng = RuleEngine(spec, [rule], min_subject_height=0.1)
    person = Track(1, spec.index("person"), np.array([0, 0, 100, 300], np.float32), 0.9)
    tiny = Track(2, spec.index("person"), np.array([0, 0, 10, 30], np.float32), 0.9)
    assert eng.update([person, tiny], (640, 480), now=0.0) == []
    cands = eng.update([person, tiny], (640, 480), now=1.0)
    assert [c.track.track_id for c in cands] == [1]  # the 30 px person (6% of 480) is never judged
    eng.reject(cands[0], retry_after_s=2.0, now=1.0)  # site setting retry_after_reject_s
    assert eng.update([person], (640, 480), now=2.0) == []  # evidence cleared
    assert len(eng.update([person], (640, 480), now=3.5)) == 1  # re-checked after 2 s, not 30 s


def test_forklift_driver_is_not_near_forklift():
    spec = load_spec(SPEC)
    rule = RuleSpec("near", "proximity", {"subject": "person", "other": "forklift", "max_gap_heights": 0.5})
    from p2e.runtime.rules import violates
    fork = Track(9, spec.index("forklift"), np.array([100, 100, 400, 400], np.float32), 0.9)
    driver = Track(1, spec.index("person"), np.array([200, 150, 280, 330], np.float32), 0.9)
    walker = Track(2, spec.index("person"), np.array([420, 200, 480, 400], np.float32), 0.9)
    assert not violates(rule, spec, driver, [fork, driver, walker], (640, 480))
    assert violates(rule, spec, walker, [fork, driver, walker], (640, 480))



def test_alert_store_survives_reopen(tmp_path):
    from p2e.runtime.store import AlertStore
    s = AlertStore(tmp_path / "a.db")
    rec = {"alert_id": "x1", "camera_id": "c", "rule": "no_vest", "track_id": 3, "box": [1.0, 2.0, 3.0, 4.0],
           "score": 0.9, "at_utc": "2026-12-12T08:00:00+00:00", "snapshot": "c_x1.jpg", "verified": True}
    s.add(rec)
    assert s.review("x1", "confirmed")
    s.close()
    s2 = AlertStore(tmp_path / "a.db")
    rows = s2.query()
    assert rows[0]["box"] == [1.0, 2.0, 3.0, 4.0] and rows[0]["review"] == "confirmed"
    assert s2.review_stats()["overall"]["precision"] == 1.0


def test_camera_passwords_are_redacted():
    from p2e.runtime.streams import redact
    assert redact("rtsp://admin:s3cret@10.0.0.5:554/ch1") == "rtsp://***@10.0.0.5:554/ch1"
    assert redact("rtsp://10.0.0.5/ch1") == "rtsp://10.0.0.5/ch1"
