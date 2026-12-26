"""Zones: a polygon per camera and rule, judged at a person's feet (bottom centre of the box).

Frame is 1000 x 1000. The zone is the left half of the frame, so its right edge is x = 0.5.
"""
import numpy as np
import pytest
import yaml

from p2e.config import RuleSpec, load_spec
from p2e.runtime.engine import CameraConfig, CameraState, Engine, SiteConfig, check_cameras
from p2e.runtime.rules import RuleEngine, check_polygon, point_in_polygon, violates
from p2e.runtime.tracker import Track
from p2e.runtime.verifier import CropVerifier
from p2e.types import Detections

SPEC = "configs/construction_ppe.yaml"
WH = (1000, 1000)
ZONE = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
FEET_X = {"inside": 250, "outside": 750, "edge": 500}
BAD_POLYGONS = {
    "two points": [[0.1, 0.1], [0.9, 0.9]],
    "above 1": [[0.1, 0.1], [1.2, 0.1], [0.5, 0.9]],
    "below 0": [[-0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
    "not numbers": [["a", "b"], [0.9, 0.1], [0.5, 0.9]],
    "three values": [[0.1, 0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
    "not a list": "left half",
}
RULES = {
    "missing_item": {"subject": "person", "item": "vest", "region": "torso", "min_overlap": 0.2},
    "proximity": {"subject": "person", "other": "forklift", "max_gap_heights": 0.5, "skip_inside": 0.6},
    "presence": {"subject": "person"},
    "zone_presence": {"subject": "person"},
}


@pytest.fixture(scope="module")
def spec():
    return load_spec(SPEC)


def person_at(spec, feet_x, track_id=1):
    return Track(track_id, spec.index("person"), np.array([feet_x - 30, 400, feet_x + 30, 600], np.float32), 0.9)


def scene(spec, kind, feet_x):
    """A person who breaks the rule if zones are ignored: no vest, or a forklift right next to them."""
    person = person_at(spec, feet_x)
    tracks = [person]
    if kind == "proximity":
        tracks.append(Track(2, spec.index("forklift"),
                            np.array([feet_x + 40, 400, feet_x + 200, 600], np.float32), 0.9))
    return person, tracks


def judge(spec, kind, feet_x, polygon):
    params = dict(RULES[kind])
    if polygon is not None:
        params["polygon"] = polygon
    person, tracks = scene(spec, kind, feet_x)
    return violates(RuleSpec("r", kind, params), spec, person, tracks, WH)


# The bug in the brief: a zone on person_near_forklift was ignored and the alert fired outside it.
def test_proximity_zone_ignores_person_outside(spec):
    assert judge(spec, "proximity", FEET_X["outside"], ZONE) is False
    assert judge(spec, "proximity", FEET_X["inside"], ZONE) is True


@pytest.mark.parametrize("kind", RULES)
@pytest.mark.parametrize("where,expected", [("inside", True), ("outside", False), ("edge", True)])
def test_zone_inside_outside_edge(spec, kind, where, expected):
    assert judge(spec, kind, FEET_X[where], ZONE) is expected


@pytest.mark.parametrize("kind", ["missing_item", "proximity", "presence"])
@pytest.mark.parametrize("where", FEET_X)
def test_no_polygon_means_whole_frame(spec, kind, where):
    assert judge(spec, kind, FEET_X[where], None) is True


def test_zone_presence_without_polygon_is_an_error(spec):
    with pytest.raises(ValueError, match="needs a zone polygon"):
        judge(spec, "zone_presence", FEET_X["inside"], None)


def test_compliant_person_inside_zone_is_fine(spec):
    person = person_at(spec, 250)
    vest = Track(2, spec.index("vest"), np.array([222, 440, 278, 520], np.float32), 0.9)
    rule = RuleSpec("no_vest", "missing_item", {**RULES["missing_item"], "polygon": ZONE})
    assert violates(rule, spec, person, [person, vest], WH) is False


def test_feet_decide_not_the_box(spec):
    """Head and body inside the zone, feet below it: not in the zone."""
    top = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]
    person = Track(1, spec.index("person"), np.array([400, 300, 460, 700], np.float32), 0.9)
    assert violates(RuleSpec("r", "presence", {"subject": "person", "polygon": top}), spec, person, [person], WH) is False


# -- a person cut off by the bottom of the frame -------------------------------------------------------------
# Their feet are below the picture, so the bottom of the box is the frame edge, not where they stand.
# A zone drawn with the mouse near the camera rarely reaches exactly y = 1.0.
NEAR_ZONE = [[0.3, 0.6], [0.7, 0.6], [0.7, 0.97], [0.3, 0.97]]  # floor area in front of the camera
TOP_HALF = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]


def cut_off(spec, x, top=500):
    """A person whose legs leave the frame at the bottom (box ends on the frame edge)."""
    return Track(1, spec.index("person"), np.array([x - 30, top, x + 30, WH[1]], np.float32), 0.9)


def judge_box(spec, kind, person, polygon):
    params = {**RULES[kind], "polygon": polygon}
    return violates(RuleSpec("r", kind, params), spec, person, [person], WH)


@pytest.mark.parametrize("kind", ["zone_presence", "missing_item", "presence"])
def test_person_cut_off_at_bottom_inside_near_zone(spec, kind):
    assert judge_box(spec, kind, cut_off(spec, 500), NEAR_ZONE) is True


@pytest.mark.parametrize("kind", ["zone_presence", "missing_item"])
def test_person_cut_off_at_bottom_beside_zone(spec, kind):
    assert judge_box(spec, kind, cut_off(spec, 850), NEAR_ZONE) is False


def test_person_cut_off_at_bottom_with_zone_far_away(spec):
    """Only the lower part of the visible body counts, so a zone up at head height does not catch them."""
    assert judge_box(spec, "zone_presence", cut_off(spec, 500, top=300), TOP_HALF) is False


def test_person_cut_off_at_bottom_zone_reaching_frame_edge(spec):
    edge_zone = [[0.3, 0.6], [0.7, 0.6], [0.7, 1.0], [0.3, 1.0]]
    assert judge_box(spec, "zone_presence", cut_off(spec, 500), edge_zone) is True


def test_feet_still_decide_when_box_ends_above_the_frame_edge(spec):
    """Feet visible at y = 0.95 (not cut off) and the zone ends at 0.90: outside, as before."""
    zone = [[0.3, 0.6], [0.7, 0.6], [0.7, 0.9], [0.3, 0.9]]
    person = Track(1, spec.index("person"), np.array([470, 500, 530, 950], np.float32), 0.9)
    assert judge_box(spec, "zone_presence", person, zone) is False


def test_second_look_keeps_person_cut_off_at_bottom(spec):
    subject = cut_off(spec, 500)
    assert second_look(spec, subject, [(subject.box, "person", 0.8)], zone=NEAR_ZONE) is True


def test_point_on_edge_and_corner_count_as_inside():
    tri = [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]
    assert point_in_polygon(0.5, 0.1, tri)       # on an edge
    assert point_in_polygon(0.9, 0.1, tri)       # on a corner
    assert point_in_polygon(0.3, 0.5, tri)       # on a sloped edge
    assert not point_in_polygon(0.5, 0.0999, tri)


@pytest.mark.parametrize("bad", BAD_POLYGONS.values(), ids=list(BAD_POLYGONS))
def test_check_polygon_rejects(bad):
    with pytest.raises(ValueError, match="test zone"):
        check_polygon(bad, "test zone")


def test_check_polygon_accepts_ints_and_tuples():
    assert check_polygon([(0, 0), (1, 0), (1, 1)], "z") == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]


# -- startup checks --------------------------------------------------------------------------------

def spec_with_zone_rule(tmp_path, polygon=None, kind="zone_presence"):
    raw = yaml.safe_load(open(SPEC, encoding="utf-8"))
    params = {"subject": "person"}
    if polygon is not None:
        params["polygon"] = polygon
    raw["rules"].append({"name": "keep_out", "kind": kind, "params": params})
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("kind", RULES)
@pytest.mark.parametrize("bad", BAD_POLYGONS.values(), ids=list(BAD_POLYGONS))
def test_bad_camera_zone_stops_startup(tmp_path, kind, bad):
    spec = load_spec(spec_with_zone_rule(tmp_path))
    rule = {"missing_item": "no_vest", "proximity": "person_near_forklift",
            "presence": None, "zone_presence": "keep_out"}[kind]
    if rule is None:  # the PPE spec has no presence rule; add one
        spec.rules.append(RuleSpec("person_seen", "presence", {"subject": "person"}))
        rule = "person_seen"
    cam = CameraConfig(id="dock-03", source="x.mp4", rules=[rule], zones={rule: bad})
    with pytest.raises(ValueError, match=f"Camera 'dock-03', zone '{rule}'"):
        check_cameras([cam], spec)


def test_bad_polygon_in_spec_stops_loading(tmp_path):
    with pytest.raises(ValueError, match="Rule 'keep_out'"):
        load_spec(spec_with_zone_rule(tmp_path, polygon=[[0.1, 0.1], [0.2, 0.2]]))


def test_zone_presence_listed_without_zone_stops_startup(tmp_path):
    cfg = SiteConfig(spec=spec_with_zone_rule(tmp_path), model="fake", alerts_dir=str(tmp_path / "a"),
                     cameras=[CameraConfig(id="dock-03", source="x.mp4", rules=["no_vest", "keep_out"])])
    with pytest.raises(ValueError, match="Camera 'dock-03': rule 'keep_out' is zone_presence and needs a zone"):
        Engine(cfg, detector=lambda frames, **kw: [Detections.empty() for _ in frames])


def test_zone_presence_stays_off_without_zone_when_rules_not_listed(tmp_path):
    """A camera that runs all rules only turns a restricted-area rule on once it has a zone for it."""
    spec = load_spec(spec_with_zone_rule(tmp_path))
    cfg = SiteConfig(spec=SPEC, model="fake", cameras=[])
    off = CameraState(CameraConfig(id="gate", source="x.mp4"), spec, cfg)
    assert "keep_out" not in [r.name for r in off.rules.rules]
    on = CameraState(CameraConfig(id="dock", source="x.mp4", zones={"keep_out": ZONE}), spec, cfg)
    assert "keep_out" in [r.name for r in on.rules.rules]


def test_zone_presence_with_zone_starts(tmp_path):
    spec = load_spec(spec_with_zone_rule(tmp_path))
    check_cameras([CameraConfig(id="dock-03", source="x.mp4", zones={"keep_out": ZONE})], spec)
    check_cameras([CameraConfig(id="gate", source="x.mp4", rules=["no_vest"])], spec)  # rule left out: fine


def test_zone_for_rule_the_camera_does_not_run(spec):
    cam = CameraConfig(id="gate", source="x.mp4", rules=["no_vest"], zones={"person_near_forklift": ZONE})
    with pytest.raises(ValueError, match="zone 'person_near_forklift' is not a rule this camera runs"):
        check_cameras([cam], spec)


def test_misspelt_zone_name(spec):
    cam = CameraConfig(id="dock", source="x.mp4", zones={"person_near_forklfit": ZONE})
    with pytest.raises(ValueError, match="person_near_forklfit"):
        check_cameras([cam], spec)


def test_unknown_rule_in_camera_list(spec):
    with pytest.raises(ValueError, match="unknown rule"):
        check_cameras([CameraConfig(id="gate", source="x.mp4", rules=["no_vets"])], spec)


@pytest.mark.parametrize("kind", ["count_at_least", "zone_presense"])
def test_unknown_rule_kind_stops_loading(tmp_path, kind):
    with pytest.raises(ValueError, match="unknown kind"):
        load_spec(spec_with_zone_rule(tmp_path, kind=kind))


def test_camera_zone_reaches_the_rule_engine(spec):
    """End to end through CameraState: the forklift alert fires inside the zone only."""
    cfg = SiteConfig(spec=SPEC, model="fake", cameras=[])
    cam = CameraConfig(id="dock", source="x.mp4", rules=["person_near_forklift"],
                       zones={"person_near_forklift": ZONE})
    check_cameras([cam], spec)
    state = CameraState(cam, spec, cfg)
    assert isinstance(state.rules, RuleEngine)
    for where, expected in [("outside", 0), ("inside", 1)]:
        _, tracks = scene(spec, "proximity", FEET_X[where])
        tracks = [Track(t.track_id + (10 if where == "inside" else 0), t.cls, t.box, t.score) for t in tracks]
        fired = sum(len(state.rules.update(tracks, WH, now=float(i))) for i in range(8))
        assert fired == expected, where


# -- second look -----------------------------------------------------------------------------------

class CropDetector:
    """Returns the given frame-space boxes, moved into the coordinates of the crop it is asked about."""

    def __init__(self, boxes, classes, scores):
        self.boxes, self.classes, self.scores = boxes, classes, scores
        self.offset = np.zeros(4, np.float32)

    def __call__(self, frames, imgsz=None, conf=None):
        if not self.boxes:
            return [Detections.empty()]
        b = np.array(self.boxes, np.float32) - self.offset
        return [Detections(b, np.array(self.scores, np.float32), np.array(self.classes, np.int64))]


def second_look(spec, subject, found, kind="zone_presence", zone=ZONE):
    """Run the verifier on a blank frame; `found` lists (box, class name, score) the crop pass sees."""
    det = CropDetector([f[0] for f in found], [spec.index(f[1]) for f in found], [f[2] for f in found])
    ver = CropVerifier(det, spec, subject_conf=spec.thresholds(0.35))
    frame = np.zeros((WH[1], WH[0], 3), np.uint8)
    _, det.offset = ver._crop(frame, subject.box, [])
    rule = RuleSpec("keep_out", kind, {"subject": "person", "polygon": zone})
    return ver.confirm(frame, rule, subject, [subject])


def test_second_look_confirms_person_found_again(spec):
    subject = person_at(spec, 250)
    assert second_look(spec, subject, [(subject.box + 4, "person", 0.8)]) is True


@pytest.mark.parametrize("kind", ["zone_presence", "presence"])
def test_second_look_drops_when_no_person_in_crop(spec, kind):
    assert second_look(spec, person_at(spec, 250), [], kind=kind) is False


def test_second_look_drops_person_found_outside_zone(spec):
    subject = person_at(spec, 495)  # feet just inside the edge on the first pass
    moved = subject.box + np.array([30, 0, 30, 0], np.float32)  # the zoomed pass puts the feet at x = 0.525
    assert second_look(spec, subject, [(moved, "person", 0.8)]) is False


def test_second_look_needs_main_pass_confidence(spec):
    subject = person_at(spec, 250)  # person threshold in the spec is 0.6
    assert second_look(spec, subject, [(subject.box, "person", 0.3)]) is False


def test_second_look_ignores_other_classes_and_far_people(spec):
    subject = person_at(spec, 250)
    far = subject.box + np.array([0, -200, 0, -200], np.float32)  # another person above, no overlap
    assert second_look(spec, subject, [(subject.box, "helmet", 0.9), (far, "person", 0.9)]) is False


# -- restricted area: drawing, dashboard editing ----------------------------------------------------

def test_builtin_spec_has_restricted_area_rule():
    from p2e.assets import resolve
    for ref in ("builtin", "accurate"):
        rules = {r.name: r for r in load_spec(resolve(ref, "spec")).rules}
        assert rules["restricted_area"].kind == "zone_presence"


def test_zones_are_drawn_on_live_view_and_snapshot(tmp_path):
    from p2e.runtime.alerts import AlertSink
    from p2e.runtime.overlay import draw_zones
    import cv2
    img = np.zeros((360, 640, 3), np.uint8)
    zones = [("RESTRICTED AREA", ZONE, True)]
    out = draw_zones(img.copy(), zones)
    assert out[300, 100].sum() > 0 and out[300, 500].sum() == 0  # filled inside the left half only
    sink = AlertSink(tmp_path / "alerts")
    a = sink.emit("cam", "restricted_area", 1, np.array([50, 100, 120, 300], np.float32), 0.9, img, True, zones=zones)
    snap = cv2.imread(str(tmp_path / "alerts" / "snapshots" / a.snapshot))
    assert snap[300, 250].sum() > 0 and snap[300, 500].sum() < 30


def make_service(tmp_path):
    from fastapi.testclient import TestClient
    from p2e import service
    cfg = SiteConfig(spec=SPEC, model="fake", alerts_dir=str(tmp_path / "alerts"),
                     cameras=[CameraConfig(id="dock", source=str(tmp_path / "none.mp4"))])
    eng = Engine(cfg, detector=lambda frames, **kw: [Detections.empty() for _ in frames])
    service.detach_all()
    service.attach(eng)
    return eng, TestClient(service.app), service


def test_dashboard_saves_a_zone_and_a_restart_keeps_it(tmp_path, monkeypatch):
    monkeypatch.delenv("P2E_READONLY", raising=False)
    monkeypatch.delenv("P2E_TOKEN", raising=False)
    eng, client, service = make_service(tmp_path)
    try:
        cam = client.get("/settings").json()["cameras"][0]
        restricted = next(r for r in cam["zone_rules"] if r["name"] == "restricted_area")
        assert restricted["running"] is False  # off until it has a zone
        r = client.put("/cameras/dock/zones/restricted_area", json={"polygon": ZONE})
        assert r.status_code == 200, r.text
        assert "restricted_area" in [x.name for x in eng.cameras["dock"].rules.rules]  # live, no restart
        assert eng.cameras["dock"].zone_overlay[0][2] is True
        saved = yaml.safe_load((tmp_path / "alerts" / "zones.yaml").read_text())
        assert saved == {"dock": {"restricted_area": ZONE}}
        again, _, _ = make_service(tmp_path)  # a restart reads the saved zone
        assert again.cameras["dock"].cfg.zones["restricted_area"] == ZONE
        service.detach_all()
        service.attach(eng)
        assert client.put("/cameras/dock/zones/restricted_area", json={"polygon": [[0.1, 0.1], [2, 2], [0, 1]]}).status_code == 400
        assert client.put("/cameras/dock/zones/no_such_rule", json={"polygon": ZONE}).status_code == 400
        assert client.put("/cameras/nope/zones/restricted_area", json={"polygon": ZONE}).status_code == 404
        assert client.delete("/cameras/dock/zones/restricted_area").status_code == 200
        assert "restricted_area" not in [x.name for x in eng.cameras["dock"].rules.rules]
    finally:
        service.detach_all()


def test_zone_editing_respects_readonly_and_token(tmp_path, monkeypatch):
    eng, client, service = make_service(tmp_path)
    try:
        monkeypatch.setenv("P2E_READONLY", "1")
        assert client.get("/settings").json()["readonly"] is True
        assert client.put("/cameras/dock/zones/restricted_area", json={"polygon": ZONE}).status_code == 403
        assert client.delete("/cameras/dock/zones/restricted_area").status_code == 403
        assert eng.cameras["dock"].cfg.zones == {}
        monkeypatch.delenv("P2E_READONLY")
        monkeypatch.setenv("P2E_TOKEN", "s3cret")
        assert client.put("/cameras/dock/zones/restricted_area", json={"polygon": ZONE}).status_code == 401
        ok = client.put("/cameras/dock/zones/restricted_area", json={"polygon": ZONE},
                        headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200
    finally:
        service.detach_all()


def test_site_file_zones_file_sits_next_to_it(tmp_path):
    site = tmp_path / "yard.yaml"
    site.write_text("spec: builtin\nmodel: builtin\ncameras:\n  - id: c1\n    source: x.mp4\n", encoding="utf-8")
    assert SiteConfig.load(site).zones_file == str(tmp_path / "yard.zones.yaml")


def test_restricted_area_end_to_end(tmp_path):
    """A person walking into the zone raises one alert with a snapshot; a person who stays outside raises none."""
    import cv2
    from p2e.runtime.alerts import AlertSink
    spec = load_spec(SPEC)
    cfg = SiteConfig(spec=SPEC, model="fake", cameras=[])
    cam = CameraConfig(id="dock", source="x.mp4", rules=["restricted_area"], zones={"restricted_area": ZONE})
    check_cameras([cam], spec)
    state = CameraState(cam, spec, cfg)
    sink = AlertSink(tmp_path / "alerts")
    frame = np.zeros((WH[1], WH[0], 3), np.uint8)
    walker, stayer = [], []
    for i in range(30):
        walker.append(Track(1, 0, np.array([900 - 25 * i, 400, 960 - 25 * i, 600], np.float32), 0.9))
        stayer.append(Track(2, 0, np.array([800, 300, 860, 500], np.float32), 0.9))
    fired = []
    for i in range(30):
        for cand in state.rules.update([walker[i], stayer[i]], WH, now=i * 0.2):
            a = sink.emit("dock", cand.rule.name, cand.track.track_id, cand.track.box, 0.9, frame, True,
                          zones=state.zone_overlay)
            fired.append((cand.track.track_id, a))
    assert [f[0] for f in fired] == [1]
    assert cv2.imread(str(tmp_path / "alerts" / "snapshots" / fired[0][1].snapshot)) is not None


def test_zone_only_camera_does_not_mark_gear():
    from p2e.runtime.overlay import draw
    img = np.zeros((360, 640, 3), np.uint8)
    person = Track(1, 0, np.array([100, 100, 160, 300], np.float32), 0.9)
    with_gear = draw(img.copy(), ["person", "helmet", "vest", "forklift"], [person], {})
    without = draw(img.copy(), ["person", "helmet", "vest", "forklift"], [person], {}, gear=False)
    amber = np.array([58, 163, 224])
    assert (with_gear == amber).all(-1).any() and not (without == amber).all(-1).any()
