import numpy as np
import pytest

from robot import paired_question, rank_routes, route_fallback, short_clock, short_clock_trial


def rule():
    tests = (route_fallback.Test("seconds", 44., False), route_fallback.Test("camera_3", .5, True))
    solo = paired_question.Rule("retry", "seconds", 10., "straight", "taper+24")
    return route_fallback.Rule(route_fallback.Condition("solo", tests), solo)


def inputs(t):
    x = np.zeros((len(rank_routes.MENU), 49))
    x[:, 0] = 64 - t
    x[:, rank_routes.PLAN + 17] = 1.
    return x


def test_switch_and_both_planners_read_separate_clocks_without_changing_the_sweep():
    x = inputs(15)
    seen = []

    def predict(table):
        seen.append(table.copy())
        return (np.zeros((len(rank_routes.MENU), 4)),) * 2

    actual = [short_clock.decide(arm, x, rule(), predict) for arm in ("f64-64", "f64-24", "f24-64", "f24-24")]
    assert actual == [("gain64", "gain", "spinhold"), ("gain24", "gain", "spinhold"),
                      ("solo64", "taper+24", "taper+24"), ("solo24", "straight", "straight")]
    np.testing.assert_array_equal(seen[0], inputs(15))
    np.testing.assert_array_equal(seen[1], inputs(55))
    np.testing.assert_array_equal(x, inputs(15))


def test_short_time_alone_never_authorises_a_handover():
    x = paired_question.features(inputs(20), False, False)
    assert short_clock.source("f64-24", x, rule()) == "solo24"
    x[paired_question.QUESTIONS.index("camera_3")] = .5
    assert short_clock.source("f24-64", x, rule()) == "gain64"
    assert short_clock.source("f24-24", None, rule()) == "gain24"


def test_assignment_checks_the_whole_online_motion_even_when_a_switch_cannot_move_the_legs():
    x = paired_question.features(inputs(24), False, False)
    row = dict(mark_tick="475", trigger_tick="", goal="0", bend="0.0", menu="shared", path="straight",
               features=",".join(map(float.hex, x)), digest="no time to move", request="straight")
    group = {a: dict(row, arm=a, source=a) for a in short_clock.PLANNERS}
    group["f24-24"] = dict(row, arm="f24-24", source="solo24")
    short_clock_trial.assign(group, rule())
    assert group["f64-24"]["source"] == "solo24"
    group["f24-24"]["digest"] = "changed"
    with pytest.raises(ValueError, match="assigned motion"):
        short_clock_trial.assign(group, rule())
