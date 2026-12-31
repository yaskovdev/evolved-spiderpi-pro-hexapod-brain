import numpy as np
import pytest

from robot import turn_bearings, turn_inputs


def test_phone_uses_unwrapped_pause_median_and_never_interpolates_a_missing_fix():
    track = np.array([[-.4, -175.], [-.2, -177.], [.21, -182.], [.5, -190.], [.63, -194.]])
    times = np.array([.2, .4, .6])
    angles, dt = turn_inputs.phone(track, times, 0.)
    np.testing.assert_equal(angles, [-6., np.nan, -18.])
    np.testing.assert_allclose(dt, [.01, .1, .03])
    shifted, _ = turn_inputs.phone(track, times, .1)
    np.testing.assert_equal(shifted, [np.nan, -14., np.nan])
    with pytest.raises(ValueError, match="no standing"):
        turn_inputs.phone(track[2:], times, 0.)


def test_no_increment_across_a_gap_and_no_substitute_for_a_missing_end():
    ticks = turn_inputs.ticks(27)
    reference = np.array([4., np.nan, 16., 20., np.nan])
    predicted = np.array([12., 20., 25., 27., 35.])
    result = turn_bearings.score(ticks, reference, predicted)
    assert result["increments"] == 2 and result["w1"] == 5.
    assert result["first"] == .6 and result["within"] == 2 / 3
    assert np.isnan(result["one"]) and np.isnan(result["final"])
    shifted = turn_bearings.score(ticks, reference, predicted, shifted=True)
    assert shifted["increments"] == 1 and shifted["w1"] == 2.


def test_short_turn_and_long_turn_get_equal_weight_and_keep_their_sign():
    rows = []
    for n, sign in ((9, 1), (128, -1)):
        ticks = turn_inputs.ticks(n)
        reference = np.full_like(ticks, 5. * sign, dtype=float)
        result = turn_bearings.score(ticks, reference, np.full_like(reference, 5.))
        rows.append(dict(group="range", reference="gyro", model="sensor", **result))
    row, = turn_bearings.summary(rows)
    assert row["cuts"] == 26 and row["mae"] == 5. and row["within"] == .5
    assert row["one_turns"] == 1 and row["one"] == 10. and row["earliest"] == .2
