import numpy as np
import pytest

from robot import search_drift as drift


def test_zero_order_drift_turns_with_the_body_and_preserves_a_requested_step():
    reports = np.array([[0., 0., 0., .8], [0., .08, 0., .6], [0., .09, np.pi, .4]])
    commands = np.zeros((10, 3))
    commands[:5, 2] = 1.
    history = reports.copy(), None, commands
    updated, _, _ = drift.register(history, "clock", {"clock": np.array([.05 + .1j])})
    np.testing.assert_allclose(updated[:, :2], [[0., 0.], [.01, .1], [-.01, .12]], atol=1e-12)
    np.testing.assert_array_equal(updated[:, 2:], reports[:, 2:])
    np.testing.assert_array_equal(history[0], reports)


def test_the_order_can_disagree_with_the_gyro_and_cannot_move_an_earlier_poll():
    reports = np.zeros((3, 4))
    reports[:, 2] = [0., .2, .2]
    commands = np.zeros((10, 3))
    commands[6:, 0] = -.5
    history = reports, None, commands
    w = {name: np.array([0., 1., 1.]) for name in ("rate", "order")}
    rate, _, _ = drift.register(history, "rate", w)
    order, _, _ = drift.register(history, "order", w)
    np.testing.assert_allclose(rate[1:, :2], np.tile(.2 * np.array([np.cos(.1), np.sin(.1)]), (2, 1)))
    np.testing.assert_array_equal(order[:2], reports[:2])
    np.testing.assert_allclose(order[-1, :2], .08 * np.array([np.cos(.2), np.sin(.2)]))
    with pytest.raises(ValueError, match="last poll"):
        drift.basis((reports, None, commands[:-1]))


def test_endpoint_calibration_recovers_signed_body_velocities_only_with_independent_turns():
    rng = np.random.default_rng(446)
    actual = np.array([.005j, .02, -.01j, -.01, .04j])
    design = []
    for _ in range(20):
        reports = np.zeros((11, 4))
        reports[:, 2] = np.r_[0., rng.normal(size=10).cumsum() * .1]
        commands = rng.uniform(-1., 1., (50, 3))
        design.append(drift.basis((reports, None, commands)).sum(axis=0))
    x = np.array(design)
    np.testing.assert_allclose(drift.fit(x, x @ actual)["plus"], actual, atol=1e-12)
    with pytest.raises(ValueError, match="unidentified"):
        drift.fit(x[:2], x[:2] @ actual)


def test_matching_the_endpoint_can_still_put_old_measurements_in_the_wrong_place():
    from robot.search_drift_report import errors

    actual = np.array([[.1, .2], [.1, .24], [.1, .30]])
    path = np.array([[0., 0.], [.04, 0.], [.10, 0.]])
    estimated = np.repeat(path[:, None, :], 6, axis=1)
    estimated[1, 2, 1] = .03
    registration, endpoint = errors(estimated, np.pi / 2, actual, np.pi / 2, np.pi)
    np.testing.assert_allclose(endpoint, 0., atol=1e-12)
    np.testing.assert_allclose(registration, [0., 0., 1., 0., 0., 0.], atol=1e-12)
    with pytest.raises(ValueError, match="polls"):
        errors(estimated[:-1], 0., actual, 0., 0.)
