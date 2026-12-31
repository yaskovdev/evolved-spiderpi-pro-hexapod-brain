import numpy as np
import pytest

from robot import sector_command as trial


def test_crossing_shifts_whole_previous_views_and_never_fills_a_gap():
    x = np.arange(4 * 3 * 7).reshape(4, 3, 7)
    real = -np.ones((3, 7))
    cases = {m: (a, b) for m, a, b in trial.replacements(real, x, 2, True)}
    assert cases["now"][0] is None
    np.testing.assert_array_equal(cases["past"][1], np.tile(real[2], (4, 1)))
    np.testing.assert_array_equal(cases["past"][0], cases["two"][0])
    np.testing.assert_array_equal(cases["crossed"][0], x[[2, 3, 0, 1], 1])
    for mode in ("now", "two", "crossed"):
        np.testing.assert_array_equal(cases[mode][1], x[:, 2])
    assert [m for m, *_ in trial.replacements(real, x, 2, False)] == ["now"]


def test_a_counterfactual_step_can_change_memory_but_not_the_command_that_actually_moved_the_robot():
    class Brain:
        def __init__(self):
            self.previous = np.zeros((2, 3))
            self.history = np.zeros(2)

        def __call__(self, obs):
            self.history += obs["walls"][:, 2]
            result = np.column_stack((self.previous[:, 0], self.history, self.previous[:, 2], np.zeros(2)))
            self.previous[:] = 100
            return result

    states = Brain(), Brain()
    states[1].history[:] = .8
    steps = [(np.zeros(3), {}), (np.array([.1, .2, .3]), {})]
    before = np.repeat([.4, .6], 7).reshape(2, 7)
    now = np.full((2, 7), .1)
    changed = trial.branch(states, steps, 1, before, now)
    np.testing.assert_allclose(changed, [[.1, .5, .3, 0.], [.1, .7, .3, 0.]])
    np.testing.assert_allclose(trial.branch(states, steps, 1, None, now)[:, 1], .9)
    np.testing.assert_array_equal(states[0].previous, 0.)
    np.testing.assert_array_equal(states[1].history, .8)


def test_score_the_rest_request_as_a_bit_not_a_walk_and_keep_the_strict_threshold():
    commands = trial.sent(np.array([[.1, 0., 0., -1., 1.], [1., .4, -.4, .01, 0.]]))
    np.testing.assert_array_equal(commands[1], [0, 0, 0, 1])
    score = trial.loss(commands, np.zeros(4))
    assert score["change"] == score["new_rest"] == .5
    assert score["error"] == .55
    assert score["energy"] == pytest.approx(.55 - np.hypot(.1, 1.) / 4)
    assert trial.loss(commands, commands[1])["lost_rest"] == .5


def test_a_long_approach_does_not_outvote_its_partner_and_unpaired_views_have_their_own_mean():
    rows = []
    for arm in "ab":
        for p in range(1, 7):
            for j in range(10 if (arm, p) == ("b", 1) else 2):
                value = int(arm == "b" and p == 1 and j > 0)
                rows.append(dict(walk=f"{arm}{p}", mode="control", model="previous", pair=j > 0,
                                 **dict.fromkeys(trial.METRICS, value)))
    summary = {(r["scope"], r["arms"]): r for r in trial.summary(trial.by_walk(rows))}
    assert summary["paired", "ab"]["change"] == pytest.approx(1 / 12)
    assert summary["all", "ab"]["change"] == pytest.approx(.9 / 12)
    assert summary["paired", "b"]["change"] == pytest.approx(1 / 6)
