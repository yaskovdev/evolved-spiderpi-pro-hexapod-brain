from types import SimpleNamespace

import numpy as np
import pytest

from robot import cause_report, rank_routes, return_body, return_scan, turn_choice as choice, turn_data
from spider import forage2d, world2d


def test_turn_method_cannot_replace_the_original_selector_on_a_nonzero_departure():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    samples[-1, 3] = .47
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    args = samples, walls, np.array([1., 0.])
    parent, bend = cause_report.replay(*args, rank_routes.Scan(None))
    assert bend != 0.
    for m in choice.METHODS:
        scan, first = cause_report.replay(*args, choice.Approach(None, m, lambda _: pytest.fail("early choice")))
        assert (scan.goal, first) == (parent.goal, bend)
        np.testing.assert_array_equal(scan.inputs, parent.inputs)


def test_close_clearance_scores_allow_a_clean_gain_but_not_a_larger_risk_or_a_tie():
    scores = np.array([[.8, .5, .3, .7], [.75, .6, .4, .8]])
    assert choice.select(scores) == 1
    scores[1, 0] -= .00001
    assert choice.select(scores) == 0
    scores[1] = [.8, .9, .3, .9]
    assert choice.select(scores) == 0
    scores[1] = [.9, .4, .2, .5]
    assert choice.select(scores) == 1
    scores[1, 2] = np.nan
    with pytest.raises(ValueError):
        choice.select(scores)


@pytest.mark.parametrize("elapsed", [3, 7])
def test_new_reports_exclude_raw_ranges_the_scan_and_everything_after_the_turn(elapsed):
    hz, rate = return_body.HZ, return_scan.RATE
    t = 8 + elapsed
    scan = SimpleNamespace(inputs=np.arange(len(rank_routes.MENU))[:, None], buffer=np.zeros((25, 4)))
    trace = dict(signal=np.zeros(((t + 1) * rate + 1, 6)), decision=np.zeros((t + 1, 18)),
                 action=np.zeros(((t + 1) * hz, 4)))
    trace["decision"][:, 0] = np.arange(1, t + 2) * hz
    trace["signal"][:, 3] = world2d.SONAR_MAX
    trace["decision"][:, 4:11] = forage2d.WALL_REACH

    def replay():
        args = turn_data.window(trace, t * hz, 8 * hz)
        return choice.features(scan, -.24, *args)

    blank = replay()
    trace["signal"][:, 4:] = .21
    trace["signal"][:max(8, t - 5) * rate + 1, 3] = .41
    trace["signal"][t * rate + 1:] = .22
    trace["decision"][t:, 1:] = .25
    trace["action"][t * hz:] = 1.
    np.testing.assert_array_equal(blank["update"], replay()["update"])
    trace["signal"][t * rate, 3] -= .01
    sounded = replay()
    trace["decision"][t - 1, 7] -= .01
    viewed = replay()
    assert not np.array_equal(blank["update"], sounded["update"])
    assert not np.array_equal(sounded["update"], viewed["update"])
    np.testing.assert_array_equal(blank["state"], viewed["state"])
    trace["action"][t * hz - 1, 0] = .25
    assert not np.array_equal(viewed["state"], replay()["state"])
    np.testing.assert_array_equal(blank["scan"], replay()["scan"])
