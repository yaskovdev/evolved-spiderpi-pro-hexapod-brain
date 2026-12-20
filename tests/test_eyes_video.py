"""robot/eyes_video.py's camera rays: python -m pytest tests/test_eyes_video.py (seconds)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robot"))
import eyes_video  # noqa: E402


class Floor:
    """A detector whose floor is a fixed mask, going on over gaps up to gap px (as floor_seg.Learned)."""

    def __init__(self, mask, gap):
        self.floor, self.gap = mask, gap

    def mask(self, frame, pitch):
        return self.floor


def middle_row(gap, hole):
    """The row where the middle ray's floor ends: floor from row 300 down, but a hole of that many rows from 340."""
    floor = np.zeros((480, 640), np.uint8)
    floor[300:] = 1
    floor[340:340 + hole] = 0
    found = eyes_video.rays(np.zeros((480, 640, 3), np.uint8), 0.39, math.radians(16.9), Floor(floor, gap))
    return found[len(found) // 2][2]


def test_rays_go_on_over_gaps_up_to_the_detectors():
    assert middle_row(0, 6) == 346
    assert middle_row(8, 6) == 300
    assert middle_row(8, 9) == 349
