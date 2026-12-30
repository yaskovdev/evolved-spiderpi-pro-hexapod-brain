import numpy as np

from robot import blind_goal as goal, blind_reference, mat_replay


def test_an_unobserved_motion_can_hide_a_bad_initial_reading():
    first = np.array([2., 2.])
    a, b = np.array([1., 2., 0.]), np.array([1.5, 2., np.pi / 2])
    estimate = np.array([1.1, 0.])
    last = goal.carry(estimate, a, b + [.1, 0., 0.])
    terms = goal.decompose(estimate, last, a, b, first, first + [0., .03])
    np.testing.assert_allclose(terms["measured"], [0., -.6], atol=1e-12)
    np.testing.assert_allclose(terms["initial"], [0., -.1], atol=1e-12)
    np.testing.assert_allclose(terms["travel"], [0., .1], atol=1e-12)
    np.testing.assert_allclose(terms["disc"], [-.03, 0.], atol=1e-12)
    np.testing.assert_allclose(terms["actual"], [.03, -.5], atol=1e-12)


def test_decision_is_chosen_by_the_blind_clock_and_fix_availability_only():
    log = [dict(time=t, seen=t == 2.) for t in (1., 2., 4.99, 5., 14., 14.01)]
    fixes = [True] * len(log)
    assert goal.selected(log, fixes) == (4, "")
    fixes[4] = None
    assert goal.selected(log, fixes) == (3, "")
    fixes[3] = None
    assert goal.selected(log, fixes) == (None, "no_late_fix")
    fixes[1] = None
    assert goal.selected(log, fixes) == (None, "no_anchor_fix")


def test_lost_tag_and_distant_fix_do_not_count_as_phone_measurements():
    track = np.array([[.6, 1], [1., 0], [1.24, 1]])
    selections = list(blind_reference.fixes(track, [dict(wall=1.)]))
    assert [(shift, k) for _, shift, k, _ in selections] == [(0., None), (-.1, 2), (.1, None)]


def test_a_second_view_does_not_supply_an_earlier_confirmation():
    log = [mat_replay.reading(1., [0., 0.], 0., distance=.9),
           mat_replay.reading(2., [.1, 0.], 0.),
           mat_replay.reading(3., [.2, 0.], 0., distance=.7)]
    one = list(goal.joint(log, 1))
    two = list(goal.joint(log, 2))
    assert two[:2] == [None, None]
    np.testing.assert_allclose(one[1][0], [.9, 0.])
    np.testing.assert_allclose(two[2][0], [.8, 0.])
