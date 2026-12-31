import math

import pytest

from robot import closing_echo as echo
from robot import closing_replay as replay


def test_switch_does_not_supply_a_rate_but_cannot_cancel_the_close_stop():
    m = echo.Monitor()
    m.read(0., 1.2, 1.)
    switch = m.read(.2, .5, 1.)
    assert switch["restart"] and switch["keep_s"] < 2. < switch["track_s"]
    following = m.read(.45, .45, 1.)
    assert not following["restart"] and following["track_s"] < 2.
    assert following["difference_rate"] == pytest.approx(-.2)
    sudden = m.read(.65, .16, 1.)
    assert sudden["restart"] and sudden["track_s"] < 0.


@pytest.mark.parametrize("missing", [math.nan, 0., 4., 5.])
def test_missing_echo_breaks_both_tracks_and_the_two_reading_check(missing):
    m = echo.Monitor()
    m.read(0., .55, 1.)
    blank = m.read(.2, missing, 1.)
    next_reading = m.read(.4, .30, 1.)
    for key in ("twice_m", "track_s", "keep_s", "difference_s"):
        assert blank[key] == next_reading[key] == math.inf
    assert next_reading["track_rate"] == 0. and next_reading["difference_rate"] is None


def test_only_a_forward_command_can_trigger_even_on_an_immediate_close_return():
    m = echo.Monitor()
    for i, f in enumerate((0., -1., .01)):
        scores = m.read(.2 * i, .22 - .02 * i, f)
        for k in ("range_m", "twice_m", "track_s", "keep_s", "difference_s"):
            assert (scores[k] < .25) == (f > 0.)


def test_frontier_takes_ties_and_hard_stops_but_not_late_or_unresolved_examples():
    def row(t, score, near=0):
        return dict(time=t, score=score, near=near)

    walks = [("box", 1., [row(.5, .3), row(.6, .1)]), ("box", 2., [row(1., .3)]),
             ("box", .4, [row(0., .1)]), ("free", None, [row(3., .3)]),
             ("other", None, [row(4., .4, 1)]), ("unresolved", None, [row(0., .2)])]
    curve = list(replay.frontier(walks, "score"))
    assert [(r["target"], r["inclusive"], r["early"], r["affected"]) for r in curve] == [
        (1, .3, 2, 2), (2, .3, 2, 2)]
