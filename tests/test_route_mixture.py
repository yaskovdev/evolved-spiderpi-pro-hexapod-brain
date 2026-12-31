import numpy as np

from robot import rank_routes, route_mixture as mixture


def test_second_in_both_forecasts_can_beat_both_winners():
    lane = np.full((len(rank_routes.MENU), 4), .125)
    lane[1:4, :] = np.array([.875, .25, .75])[:, None]
    loose = lane.copy()
    loose[[1, 2]] = lane[[2, 1]]
    choice = mixture.decisions(lane, loose, 0.)
    assert choice["blend"] == choice["low"] == rank_routes.MENU[3]
    assert choice["short"] == rank_routes.MENU[1]
    assert mixture.reachable(lane, loose) == (14, 14)


def test_a_single_weight_can_pass_both_nonstrict_checks_but_not_a_strict_check():
    a = np.array([[.5, .5, .25, .5], [.75, .25, .5, .75]])
    b = np.array([[.5, .5, .25, .5], [.75, .75, .5, .25]])
    assert mixture.reachable(a, b) == (3, 2)
    a[1, 0], b[1, 0] = .25, .75
    assert mixture.reachable(a, b) == (1, 2)


def test_a_third_path_wins_only_in_an_interval_the_grid_misses():
    a = np.array([[0., 0., 0., 0.], [1., 1., .875, 1.], [1., 1., .25, 1.], [1., 1., .5, 1.]])
    b = a.copy()
    b[1:, 2] = [.25, .875, .5]
    a[3, 2] = b[3, 2] = .5625 + 1e-10
    for scores in (a, b):
        scores[1, 2] -= .005
        scores[2, 2] += .005
    assert mixture.reachable(a, b) == (14, 14)
    mixture.grid_check(a, b, 6, 6)
