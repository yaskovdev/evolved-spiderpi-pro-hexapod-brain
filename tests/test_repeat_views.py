import numpy as np
import pytest

from robot import repeat_views as v


def test_fixed_clock_never_uses_a_future_image_or_replaces_a_stale_one():
    times = np.array([.43, .501, 1.5, 2.4, 2.55, 3.45])
    np.testing.assert_array_equal(v.clock(times, .5), [0, 2, 3, 5])
    times[3] = 2.29
    with pytest.raises(ValueError, match="stale"):
        v.clock(times, .5)


def test_a_near_edge_or_an_out_of_range_point_is_not_a_fresh_chance():
    centre = v.chance("disc-c1.0-e100")
    assert .54 < centre <= .55
    assert 0. < v.chance("disc-f0.87-r0.5-eauto") < centre
    assert not v.chance("disc-c0.5-eauto") and not v.chance("disc-c2.0-eauto")


def test_held_out_position_and_its_other_exposure_cannot_vote():
    row = dict(film="target", place="centre", exposure="e100", pitch=19., phase=.5, independent=.55, pattern="0100")
    other = dict(row, place="side", pattern="1111")
    rows = [row, other, dict(row, exposure="eauto", pattern="0000")]
    a, b, c = list(v.forecasts(rows))[:3]
    assert a["rate"] == b["rate"] == c["rate"] == 4 / 5
    assert a["previous"] == c["previous"] == .5
    assert b["previous"] == 4 / 5
