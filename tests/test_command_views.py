import numpy as np
import pytest

from robot import command_views
from spider import forage2d


def test_one_different_gait_tick_invalidates_a_matching_sent_command():
    command = np.array([.3, .2, 0.])
    ticks = np.tile(command, (4, 1))
    assert command_views.supported(command, command + .0005, ticks)
    assert not command_views.supported(command, command, ticks[:0])
    ticks[1, 1] = 0.
    assert not command_views.supported(command, command, ticks)


def test_a_first_raw_detection_does_not_supply_an_error_when_its_depth_was_rejected():
    row = dict(raw0=1, seen0=0, raw1=1, seen1=0)
    poses = np.zeros((2, 3))
    disc = np.array([1. + forage2d.CAMERA_X, 0.])
    draws = np.array([[0., 0.], [0., -6.]])

    def predictions():
        return {r["error"]: r for r in command_views.forecast(row, (poses, disc, (0., 2.4)), draws)}

    out = predictions()
    assert out["raw"]["view"] == pytest.approx(.955)
    assert out["fixed"]["view"] == pytest.approx(.955 / 2)
    assert out["nearby"]["observed"] == 0 and out["raw"]["observed"] == 1
    poses[0, 2] = 180.
    assert predictions()["raw"]["scene"] == pytest.approx(.55)
    poses[1, 2] = 180.
    assert predictions()["raw"]["scene"] == 0.
