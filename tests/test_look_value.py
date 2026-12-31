import numpy as np

from robot import look_value


def test_outcomes_and_later_observations_cannot_enter_the_earlier_decision():
    rng = np.random.default_rng(355)
    folds = np.repeat(np.arange(4), 6)
    first = rng.normal(size=(24, 2))
    second = np.column_stack((first, rng.normal(size=24)))
    labels = rng.integers(0, 2, size=(24, 3, 3)).astype(float)
    base = look_value.fold(first, second, labels, folds, 0)
    labels[folds == 0] = 1. - labels[folds == 0]
    np.testing.assert_array_equal(base, look_value.fold(first, second, labels, folds, 0))
    second[folds == 0] = np.nan
    late = look_value.fold(first, second, labels, folds, 0)
    np.testing.assert_array_equal(base[:, [0, 2]], late[:, [0, 2]])
    assert np.isnan(late[:, 1]).all()


def test_a_sweep_that_runs_out_of_time_cannot_replan_or_undo_its_cost():
    folds = np.repeat(np.arange(3), 4)
    first = np.ones((12, 2))
    second = np.ones((12, 3))
    second[0] = np.nan
    labels = np.zeros((12, 3, 3))
    labels[:, :2, 0] = 1.
    labels[:, 2, 1:] = 1.
    labels[0, 2] = labels[0, 1]
    _, choices = look_value.predict(first, second, labels, folds, verify=True)
    np.testing.assert_array_equal(choices[0], [1, 1, 1])
    np.testing.assert_array_equal(choices[1:], 2)


def test_lost_returns_stay_on_the_clock_and_nearby_ranges_wrap_with_the_gyro():
    angle = np.radians([359., -35., 30., 0., 361.])
    ranges = np.array([4., 1., .5, .4, .7])
    np.testing.assert_allclose(look_value.field(angle, ranges), [.5, 1., .4, 2 / 3, 1., 1.])


def test_prefix_includes_the_report_at_the_fork_but_not_the_raw_echo_or_later_view():
    signal = np.zeros((21, 6))
    signal[:, 3] = 4.
    signal[15, 3] = .9
    signal[16:, 3] = .2
    signal[:, 4] = .1
    views = np.zeros((4, 18))
    views[:, 0] = [25, 50, 75, 100]
    views[:, 4:11] = 2.
    views[-1, 4:11] = .1
    views[:, 11] = 1.
    reports, images, _ = look_value.prefix(signal, views, 25, 75)
    result = look_value.window(reports, images, 0)
    np.testing.assert_allclose(result[7:9], [.9, .1])
    np.testing.assert_allclose(result[-6:], [1.5, 0., 1.5, 0., 1.5, 0.])
