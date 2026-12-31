import numpy as np
import pytest

from robot import gain_choices, gain_sweep


def forecasts():
    from robot import rank_routes

    p, r = np.zeros((2, len(rank_routes.MENU), 4))
    p[1] = [.85, .7, .6, .8]
    p[2] = [.90, .6, .5, .7]
    r[1] = [.55, .8, .4, .9]
    r[2] = [.75, .7, .5, .9]
    return p, r


def test_common_forecast_is_not_each_proposals_own_confidence():
    p, r = forecasts()
    d = gain_choices.compare(p, r)
    assert d["practice"] != d["ratio"]
    assert d["gain"] == d["reverse-gain"] == d["ratio"]
    assert d["own"] == d["guard"] == d["practice"]
    assert d["gain_delta"] == pytest.approx(.20)
    assert d["own_delta"] == pytest.approx(-.10)
    assert d["reverse_delta"] == pytest.approx(.05)
    assert gain_choices.margin(d, "guard") is None


def test_guard_allows_equal_secondary_outcomes_but_no_rule_switches_on_a_clear_tie():
    p, r = forecasts()
    r[2, 1:] = [.8, .5, .9]
    d = gain_choices.compare(p, r)
    assert d["guard"] == d["ratio"] != d["own"]
    p[1:3, 0] = r[1:3, 0] = .75
    d = gain_choices.compare(p, r)
    assert d["practice"] != d["ratio"]
    assert all(d[m] == d["practice"] for m in gain_choices.RULES)


def test_same_path_cannot_be_switched_and_the_default_can_be_a_proposal():
    p, r = forecasts()
    p[1] = [.30, .3, .2, .4]
    d = gain_choices.compare(p, r)
    assert d["practice"] == d["ratio"]
    assert all(gain_choices.margin(d, m) is None for m in gain_choices.RULES)
    p[0] = [.99, .5, .5, .7]
    d = gain_choices.compare(p, r)
    assert d["practice"] == "spinhold"
    assert d["gain"] == d["ratio"] != d["practice"]


def test_sweep_switches_tied_groups_together_and_never_a_veto():
    scores = np.array([.3, -.2, .3, -np.inf, 0.])
    a = np.array([[0, 1], [0, 1], [0, 1], [1, 1], [0, 1]])
    b = 1 - a
    cuts = np.array([-np.inf, -.2, 0., .1, .3, np.inf])
    switched, counts = gain_sweep.sweep(cuts, scores, a, b)
    np.testing.assert_array_equal(switched, [4, 3, 2, 2, 0, 0])
    for i, cut in enumerate(cuts):
        np.testing.assert_array_equal(counts[i], np.where((scores > cut)[:, None], b, a).sum(axis=0))


def test_common_cut_keeps_another_rooms_last_result_until_its_own_switch():
    rows = []
    for room in ("gate", "centre"):
        for stream in ("native", "block"):
            for cut in (-np.inf, 0., (.25 if room == "gate" else .5), np.inf):
                switched = int(cut < (.25 if room == "gate" else .5))
                rows.append(dict(room=room, condition="both-" + stream, search="reveal", rule="gain", cut=cut,
                                 switched=switched, **dict.fromkeys(gain_sweep.METRICS, switched)))
    joint = {r["cut"]: r for r in gain_sweep.common(rows, "gain")}
    assert joint[.25]["gate_native_touch"] == 0
    assert joint[.25]["centre_block_touch"] == 1
    assert joint[.5]["centre_block_touch"] == 0


def test_failure_before_departure_stays_in_every_cut_and_the_hindsight_bound():
    row = dict(condition="both-native", room="centre", search="reveal", departure=0, touch=1, clean=0,
               hit=0, any_load=0)
    for name in ("practice", "ratio", *gain_choices.RULES):
        row[name] = 0
        row[name + "_contact_s"] = .122
    bounds, curves = gain_sweep.tables([row])
    assert bounds[0]["min_touch"] == 1 and bounds[0]["max_clean"] == 0
    assert all(r["switched"] == 0 and r["touch"] == 1 and r["contact_ms"] == 122 for r in curves)
