import numpy as np

from p2e.runtime.tiles import TiledDetector, add_new, tile_windows
from p2e.types import Detections


def test_tile_windows_cover_the_frame_with_overlap():
    ws = tile_windows(2048, 1360, "2x2")
    assert len(ws) == 4
    assert min(w[0] for w in ws) == 0 and max(w[2] for w in ws) == 2048
    assert max(w[3] for w in ws) == 1360
    assert ws[1][0] < ws[0][2]  # neighbouring tiles overlap


def test_top_layout_stays_in_the_upper_part():
    ws = tile_windows(2000, 1000, "top:1x2", top_share=0.6)
    assert len(ws) == 2 and max(w[3] for w in ws) == 600


def test_add_new_keeps_full_frame_and_skips_partial_duplicates():
    full = Detections(np.array([[0, 0, 100, 300]], np.float32), np.array([0.9], np.float32), np.array([0]))
    tiles = Detections(np.array([[0, 0, 100, 150], [500, 500, 520, 560]], np.float32),
                       np.array([0.95, 0.7], np.float32), np.array([0, 0]))
    out = add_new(full, [tiles])
    assert len(out.boxes) == 2  # the partial upper-body box is dropped, the far person is added
    assert out.boxes[0].tolist() == [0, 0, 100, 300]


class _Fake:
    def __call__(self, frames, imgsz=None, conf=None):
        f = frames[0]
        h, w = f.shape[:2]
        return [Detections(np.array([[w - 10, h - 10, w, h]], np.float32), np.array([0.8], np.float32), np.array([0]))]


def test_tiled_detector_drops_boxes_cut_by_inner_tile_edges():
    det = TiledDetector(_Fake(), "1x2")
    out = det([np.zeros((100, 200, 3), np.uint8)])[0]
    # the full-frame box sits at the frame corner and is kept; the left tile's corner box touches an inner edge
    assert len(out.boxes) == 1
