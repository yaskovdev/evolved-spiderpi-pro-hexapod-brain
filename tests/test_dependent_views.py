import math

import numpy as np
import pytest

from robot import dependent_views as views, look_pair_audit, target_search
from spider import sonar_route


def test_repeated_blank_only_changes_possible_centres_and_less_than_a_fresh_blank():
    visible = target_search.view(target_search.CENTRES, 0.)[0]
    for method, factor in (("fresh", .45), ("repeat", .89)):
        b = views.Belief(method)
        for t in (0, 1):
            b.observe(t, None, 0., False, np.nan, np.nan)
        np.testing.assert_array_equal(b.log_weight[~visible], 0.)
        np.testing.assert_allclose(np.exp(b.log_weight[visible]), .45 * factor)


def test_latest_tie_per_visible_centre_across_the_heading_wrap():
    b = views.Belief("repeat")
    b.history = [(0., np.array([True, False, False]), True),
                 (math.radians(15.), np.array([True, True, False]), True),
                 (0., np.array([True, False, False]), False)]
    field = np.ones(3, bool)
    np.testing.assert_allclose(b.forecast(math.tau, field), [.11, .73, .55])
    np.testing.assert_allclose(b.forecast(math.tau, field, after_hit=0.), [.91, .91, .91])
    np.testing.assert_allclose(b.forecast(math.tau, field), [.11, .73, .55])


def test_expiry_applies_at_the_next_exposure_not_the_current_decision():
    b = views.Belief("repeat")
    b.observe(0, None, 0., True, 0., 1.05)
    at_ten = b.choose(9)[1][0]
    at_eleven = b.choose(10)[1][0]
    np.testing.assert_allclose(at_eleven, .91 * at_ten)
    assert .89 < at_ten < .91


def test_a_late_turn_can_change_the_request_without_changing_the_walk():
    def motion(n, turn):
        action = np.zeros((n, 4))
        action[102:, 0] = turn
        d = np.zeros((1, 18))
        d[0, 0], d[0, 11] = 100, np.inf
        return dict(queue=np.array([[100, 102, turn, 0, 0, 0]]), decision=d, signal=np.zeros((21, 6)),
                    action=action, q=np.zeros((n + 1, 32)), touch=np.zeros(n * 20), belly=np.zeros(n * 20),
                    detection=np.zeros((1, 9)), views=np.zeros((1, 10)))

    for n, changed in ((100, None), (102, None), (103, 102)):
        assert look_pair_audit.difference(motion(n, 0.), motion(n, 1.), "100") == (100, changed)
    with pytest.raises(ValueError, match="not a turn"):
        look_pair_audit.difference(motion(103, 0.), motion(103, 1.), "125")


def test_forecasts_use_only_the_issued_turn_gyro_and_delivered_reports():
    gyro = np.array([0., .4, .83, .83, .81])
    reports = np.zeros((5, 3))
    reports[2] = [1., -.19, 1.07]
    issued = np.array([sonar_route.turn(t) for t in np.radians([28., 28., 0., -14., -28.])])
    for method in views.METHODS:
        b = views.Belief(method)
        for i, expected in enumerate(look_pair_audit.forecasts(method, gyro, reports, issued)):
            b.observe(i, None, gyro[i], *reports[i])
            b.previous_turn = np.radians([0., 28., 28., 0., -14.][i])
            turn, scores = b.choose(i)
            np.testing.assert_allclose(np.r_[turn, scores], expected, rtol=0., atol=1e-12)
