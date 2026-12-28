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


def test_a_sector_ray_sees_a_leg_between_the_middle_lines_but_not_a_speck():
    # exp263: a chair's leg (dark, 14 px wide) halfway between the middle ray and its left neighbour, and a 3 px speck.
    floor = np.zeros((480, 640), np.uint8)
    floor[250:] = 1
    step = 2 * eyes_video.FIELD / (eyes_video.WALL_RAYS - 1)
    x = int(round(eyes_video.CX - eyes_video.F * math.tan(step / 2)))
    floor[250:380, x - 7:x + 7] = 0
    speck = int(round(eyes_video.CX + eyes_video.F * math.tan(step * 1.5)))
    floor[250:380, speck:speck + 3] = 0
    args = np.zeros((480, 640, 3), np.uint8), 0.39, math.radians(16.9), Floor(floor, 8)
    thin = [r[3] for r in eyes_video.rays(*args)]
    wide = [r[3] for r in eyes_video.rays(*args, sector=9)]
    leg = eyes_video.floor_distance(380, 0.39, math.radians(16.9))
    assert min(thin) > 1.0
    assert abs(wide[3] - leg / math.cos(step / 2)) < 0.05 and abs(wide[4] - wide[3]) < 0.05, wide
    assert wide[1] > 1.0 and wide[2] > 1.0, wide
