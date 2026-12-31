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


def test_pooled_bounds_keep_stops_and_exclude_the_old_test():
    from robot.mixture_sets import bounds

    actions = dict.fromkeys(mixture.METHODS, 0)
    stop = dict(condition="both", search="spinhold", room="gate", departure=0, expert_contacts=0,
                touch=0, clean=0, two=1, full=1, checked=1, unchecked=1, **actions)
    strike = dict(stop, room="centre", departure=1, expert_contacts=2, touch=1, clean=2,
                  full=3, checked=3, blend=1)
    pooled, = (r for r in bounds([stop, strike, dict(stop, room="old")])
               if r["room"] == "pooled" and r["contacts"] == "all")
    assert (pooled["n"], pooled["departures"], pooled["third"]) == (2, 1, 1)
    assert (pooled["two_floor"], pooled["checked_floor"], pooled["checked_ceiling"]) == (1, 0, 1)
