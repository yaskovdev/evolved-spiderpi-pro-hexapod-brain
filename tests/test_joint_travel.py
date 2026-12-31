import numpy as np
import pytest

from robot import joint_travel as travel


def test_alternating_reads_precede_the_command_of_the_same_tick():
    commands = np.arange(6)[:, None] + np.full((6, 18), 500)
    history = travel.targets(commands)
    np.testing.assert_array_equal(history[3], np.tile([501, 502], 9))
    np.testing.assert_array_equal(history[4], np.tile([503, 502], 9))
    travel.alternated(history)
    history[3, 0] += 1
    with pytest.raises(AssertionError):
        travel.alternated(history)


def test_a_planted_foot_after_a_left_turn_is_not_a_sideways_step():
    points = np.zeros((4, 6, 3))
    points[1, :, 0] = .2
    points[3, :, 1] = -.2
    yaw = np.array([0., 0., 0., np.pi / 2])
    np.testing.assert_allclose(travel.step(points, yaw), 0., atol=1e-15)
    points[3, :, 0] = -.04
    points[1, 0, 2] = .3
    points[3, 0, 0] = .2
    np.testing.assert_allclose(travel.step(points, yaw)[3], [.02, 0.], atol=1e-12)


def test_window_must_have_two_real_fixes_and_not_extend_past_the_gait():
    track = np.array([[.04], [1.0], [2.13], [3.], [4.08]])
    assert [r[:3] for r in travel.intervals(track, 100)] == [(0, 1, 25)]
    assert [r[:3] for r in travel.intervals(track, 100, -.10)] == [(3, 72, 100)]


def test_blind_estimate_uses_only_gait_samples_complete_at_the_decision():
    from robot import joint_report

    body = dict(began=1., log=[[.02], [.08], [.125]])
    log = [dict(robot_clock=t) for t in (1., 1.079, 1.125)]
    np.testing.assert_array_equal(joint_report.at_decisions(body, log), [0, 1, 3])


def test_travel_correction_rotates_with_the_body_without_future_samples():
    rng = np.random.default_rng(370)
    commands = rng.uniform(-1., 1., (30, 3))
    rates = np.full(30, 90.)
    demand = rng.integers(350, 650, (30, 18))
    measured = travel.targets(demand)
    weights = {k: rng.normal(size=6 if k == "fit" else 10) for k in travel.FITS}
    x = commands, rates, demand, measured
    paths = travel.predict(*x, weights)
    for k in (5, 16, 25):
        before = travel.predict(*(v[:k] for v in x), weights)
        np.testing.assert_allclose(before["read"], paths["read"][:k + 1], atol=1e-14)
    np.testing.assert_array_equal(paths["fit"][:, 2], paths["elapsed"][:, 2])
