import numpy as np
import pytest

from robot import echo_release, release_report, return_body, return_scan, return_walk
from spider import belief_return, belief_step, world2d


@pytest.mark.parametrize("pair, expected", [
    ((.25, .31), {"gap", "last", "twice"}),
    ((.24, .31), {"last"}),
    ((world2d.SONAR_MAX, .31), {"gap", "last"}),
    ((.31, world2d.SONAR_MAX), {"gap"}),
    ((world2d.SONAR_MAX, world2d.SONAR_MAX), {"gap"}),
    ((.31, .24), set()),
])
def test_release_uses_only_the_last_two_delivered_reports_once_per_walk(pair, expected):
    for rule in echo_release.RULES:
        pause = echo_release.Pause(rule)
        assert pause.brake(25, 100)
        for tick, reading in zip(range(30, 50, 5), [.28, .29, .30, pair[0]], strict=True):
            assert not pause.lower(tick, reading)
            assert pause.waiting
        assert pause.lower(50, pair[1]) == (rule not in expected)
        assert pause.released == (rule in expected)
        assert not pause.waiting
        assert not pause.brake(55, 100)


def test_mid_demand_cut_waits_for_a_fresh_decision_and_never_extends_the_deadline():
    pause = echo_release.Pause("twice")
    assert pause.brake(30, 75)
    for tick in range(35, 75, 5):
        assert not pause.lower(tick, .35)
        assert pause.waiting
    assert not pause.lower(75, .35)
    assert pause.released
    late = echo_release.Pause("twice")
    assert not late.brake(55, 75)
    assert not late.waiting


def test_new_forward_demand_after_release_stops_on_the_current_echo(monkeypatch):
    class Teacher:
        memory = None
        previous = np.zeros((1, 3))

        def __call__(self, observation):
            # A sidestep at release means the old demand cannot trip the second stop.
            forward = observation["time"] != 2.
            return np.array([[0., float(forward), float(not forward), 0.]])

    monkeypatch.setattr(belief_step, "confirmed", lambda memory: (np.array([[1., 0.]]), None))
    monkeypatch.setattr(belief_return, "sent", lambda *args: None)
    monkeypatch.setattr(return_scan, "clock", lambda seed, seconds: (np.ones(21, bool), np.zeros(21)))
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    body = return_body.Body(room, seconds=4)
    body.echo = lambda: .22 if body.tick in (500, 1500) else .50
    pause = echo_release.Pause("twice")
    stop, _, trace = return_walk.drive(lambda n: Teacher(), room, body, "stock", pause=pause)
    assert pause.released and (pause.cut, pause.due) == (25, 50)
    assert stop == "near" and len(trace["action"]) == 75
    np.testing.assert_array_equal(trace["action"][:50, :3], 0.)
    np.testing.assert_array_equal(trace["action"][50:, 2], 1.)
    assert trace["signal"][-1, 3] == .22


def test_matched_release_rate_uses_last_opportunities_not_all_stops_and_is_refit_in_each_draw():
    def group(last, twice, before, after):
        def result(released, score):
            return dict(released=released, **dict.fromkeys(release_report.METRICS, score))
        return dict(wait=result(0, before), last=result(last, after), twice=result(twice, 0))

    batch = [group(1, 1, 0, 1), group(1, 0, 1, 0), group(0, 0, 1, 1)]
    weights = np.array([[1, 1, 1], [2, 1, 0], [0, 0, 3], [0, 2, 1]])
    np.testing.assert_allclose(release_report.thin(batch, weights)[:, 0], [2, 1 + 2 / 3, 3, 3])
