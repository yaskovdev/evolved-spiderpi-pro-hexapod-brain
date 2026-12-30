import numpy as np

from robot import mat_echo


def test_low_rim_just_visible_at_nominal_height_but_not_from_higher_or_narrower():
    m, d = mat_echo.scene(.50, 0.)
    nominal = mat_echo.predictions(m, d, .11, 16)
    np.testing.assert_allclose(nominal["edge"], np.hypot(.375, .107))
    np.testing.assert_allclose(nominal["floor"], .11 / np.sin(np.radians(16)))
    assert nominal["both"] == nominal["edge"] < nominal["floor"] < nominal["horizontal"]
    for height, angle in ((.13, 16), (.11, 8)):
        pred = mat_echo.predictions(m, d, height, angle)
        assert pred["both"] == pred["floor"] < pred["edge"] == pred["horizontal"]


def test_off_axis_target_and_floor_have_separate_returns():
    m, d = mat_echo.scene(*mat_echo.placement("disc-f0.94-r0.34-eauto"))
    pred = mat_echo.predictions(m, d, .11, 16)
    assert pred["floor"] < .6 < pred["edge"]


def test_unavailable_sample_breaks_a_burst_and_stays_in_the_denominator():
    s = mat_echo.describe(np.array([.5, .5, np.nan, .59, .59, 4., .6]))
    assert s["short"] == 4 and not s["burst"] and s["unavailable"] == 2 and s["n"] == 7


def test_many_far_placements_cannot_outvote_a_miss_at_the_near_mat():
    predictions = []
    for near, x in ((1, .5), (0, 1.), (0, 1.5)):
        predictions.extend(mat_echo.comparison(dict(near=near, walk=f"disc-c{x}-e100"), np.full(20, x)))
    result = {r["model"]: r["balanced"] for r in mat_echo.balanced(predictions)
              if r["height"] == .11 and r["degrees"] == 16}
    assert result == {"horizontal": .5, "edge": 0., "floor": .5, "both": .5}
