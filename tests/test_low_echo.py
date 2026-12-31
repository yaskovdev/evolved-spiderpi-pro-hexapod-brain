import numpy as np

from robot import low_echo, mat_echo


def test_nose_down_brings_the_rim_into_the_beam_and_lowers_the_floor_range():
    high = np.array([4., 4., .18])
    pitch = np.radians([0., 4., 4.])
    pred = low_echo.predict(high, .50, 0., .13, 16, pitch)
    assert pred["rim"][0] == 4. and .37 < pred["rim"][1] < .40
    assert pred["floor"][1] < pred["floor"][0]
    assert pred["both"][2] == .18
    np.testing.assert_array_equal(low_echo.predict(high, .50, np.radians(17.), .13, 16, pitch)["rim"], high)


def test_a_gap_and_a_new_walk_cannot_create_an_onset():
    echo = np.array([4., .5, 4., .5, 4., .5, 4., .5])
    predicted = np.array([4., .5, 4., .5, 4., .5, .4, .5])
    timed = np.ones(len(echo), bool)
    timed[2] = False
    previous = np.ones_like(timed)
    previous[[0, 5]] = False
    r = low_echo.counts(echo, predicted, timed, previous, mat_echo.short(echo))
    assert (r["onsets"], r["called"], r["caught"]) == (2, 1, 1)
    assert r["balanced"] == 1 / 6
