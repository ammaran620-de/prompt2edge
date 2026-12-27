import numpy as np

from p2e.runtime.twostage import TwoStage, square_crop


def test_square_crop_head_region_is_square_and_sized():
    frame = np.zeros((480, 640, 3), np.uint8)
    out = square_crop(frame, np.array([100, 100, 160, 300], np.float32), "top", 128)
    assert out.shape == (128, 128, 3)


def test_square_crop_tiny_box_is_skipped():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert square_crop(frame, np.array([10, 10, 11, 12], np.float32), "top", 128) is None


def test_square_crop_clips_at_frame_edge():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = square_crop(frame, np.array([-20, -20, 40, 200], np.float32), "torso", 64)
    assert out.shape == (64, 64, 3)


class _Part:
    def __init__(self, score):
        self.score = score

    def missing(self, frame, box):
        return self.score


def test_violates_uses_each_rule_threshold():
    two = TwoStage.__new__(TwoStage)
    two.parts = {"no_helmet": _Part(0.3), "no_vest": _Part(None)}
    two.thresholds = {"no_helmet": 0.2, "no_vest": 0.5}
    box = np.array([0, 0, 10, 10], np.float32)
    assert two.violates(None, box, "no_helmet")
    assert not two.violates(None, box, "no_vest")  # no crop, no alert


def test_rule_engine_judge_overrides_the_frame_vote():
    from p2e.config import load_spec
    from p2e.runtime.rules import RuleEngine
    from p2e.runtime.tracker import Track
    from pathlib import Path
    spec = load_spec(Path(__file__).resolve().parents[1] / "p2e" / "assets" / "ppe.yaml")
    rules = [r for r in spec.rules if r.name == "no_vest"]
    person = Track(1, spec.index("person"), np.array([0, 0, 50, 150], np.float32), 0.9)
    # no vest box at all: the detector-only vote fires; a judge that sees a vest keeps it quiet
    quiet = RuleEngine(spec, rules, judge=lambda rule, t, ts, wh: False)
    loud = RuleEngine(spec, rules)
    fired_q = sum(len(quiet.update([person], (640, 480), now=i * 0.2)) for i in range(10))
    fired_l = sum(len(loud.update([person], (640, 480), now=i * 0.2)) for i in range(10))
    assert fired_q == 0 and fired_l == 1


def test_bundled_two_stage_loads_for_ppe_only():
    from pathlib import Path
    from p2e.assets import SPEC, ASSETS
    from p2e.config import load_spec
    from p2e.runtime.engine import load_two_stage
    two = load_two_stage(load_spec(SPEC))
    assert two is not None and set(two.parts) == {"no_helmet", "no_vest"}
    wild = load_spec(next((ASSETS / "showcase_wildlife").glob("*.yaml")))
    assert load_two_stage(wild) is None


def test_bundled_vote_runs_on_a_frame_and_skips_other_rules():
    from p2e.assets import SPEC
    from p2e.config import load_spec
    from p2e.runtime.engine import load_two_stage
    from p2e.runtime.tracker import Track
    spec = load_spec(SPEC)
    two = load_two_stage(spec)
    frame = np.full((480, 640, 3), 127, np.uint8)
    person = Track(1, spec.index("person"), np.array([200, 100, 300, 400], np.float32), 0.9)
    by = {r.name: r for r in spec.rules}
    assert two.vote(frame, by["no_vest"], spec, person, [person], (640, 480)) in (True, False)
    assert two.vote(frame, by["person_near_forklift"], spec, person, [person], (640, 480)) is None
