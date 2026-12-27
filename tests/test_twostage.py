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
