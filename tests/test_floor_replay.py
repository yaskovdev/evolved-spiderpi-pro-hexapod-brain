import math

import numpy as np

from robot import floor_replay as replay


def test_a_disc_report_is_not_permission_to_ignore_an_occluder():
    pitch = math.radians(19.)
    frame, images = replay.occlusion(pitch, 1., 0.)
    before = replay.ranges(images["leg"], pitch)
    assert before[3] < 1.
    assert replay.ranges(images["disc"], pitch)[3] > before[3] + 0.02
    np.testing.assert_array_equal(replay.ranges(images["green"], pitch), before)
    assert not images["green"][images["leg"] == 0].any()
    for mask in replay.masks(frame, images["sector"], pitch, []).values():
        np.testing.assert_array_equal(mask, images["sector"])


def test_only_a_green_patch_at_the_measured_bearing_is_floor():
    pitch = math.radians(16.9)
    frame = np.full((480, 640, 3), (60, 150, 110), np.uint8)
    floor = np.zeros(frame.shape[:2], np.uint8)
    left = replay.masks(frame, floor, pitch, [(math.radians(20), 1., 5.)])["green"]
    assert left[:, :320].any() and not left[:, 320:].any()
    assert not floor.any()
