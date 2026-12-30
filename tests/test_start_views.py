import math

import numpy as np

from robot import start_views


def test_second_view_is_the_first_in_window_and_precedes_the_motion_by_a_gait_tick():
    times = np.array([.9, 1.05, 1.18, 1.26])
    assert start_views.next_view(times, 0, 1.21) is None
    assert start_views.next_view(times, 0, 1.40) == 2
    assert start_views.next_view(np.array([.90, 1.41]), 0) is None


def test_pair_compensates_yaw_about_body_not_about_the_camera():
    first = start_views.vector((0., .9))
    point = np.array([math.cos(math.radians(20.)) - .1, -math.sin(math.radians(20.))])
    second = start_views.vector((math.atan2(point[1], point[0]), np.linalg.norm(point)))
    assert start_views.disagreement(first, second, 20.) < 1e-12
    assert start_views.disagreement(first, second, 0.) > .125
    assert np.isinf(start_views.disagreement(first, start_views.vector((0., .59)), 0.))


def test_straight_ahead_is_not_a_missing_view():
    row = dict(angle=0., distance=.9, score=7.)
    for angle in (0., "0.0"):
        np.testing.assert_allclose(start_views.vector(start_views.read_view(dict(row, angle=angle))), [1., 0.])
    assert start_views.read_view(dict(angle="")) is None


def test_a_missing_reference_does_not_count_as_an_accurate_pair():
    rows = [dict(lag=.1, height=np.inf, eligible=1, seen0=1, seen1=1, mapped=0,
                 pair=1, cm0=None, cm1=5., gap_cm=1.)]
    row = next(start_views.summary(rows))
    assert row["pairs"] == 1 and row["timed"] == row["inside"] == 0
    assert row["cm0"] is None and row["cm1"] is None
