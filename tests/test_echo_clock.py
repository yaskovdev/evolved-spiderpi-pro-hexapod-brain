import numpy as np

from robot import echo_clock as clock


def test_crossings_use_each_echo_once_through_reversals_and_omit_an_incomplete_tail():
    yaw = np.array([0., -51., -85., -83., -122., -171., -188.])
    assert list(clock.windows(yaw, -1)) == [(0, 2, -42.), (2, 5, -126.)]


def test_failed_read_keeps_its_phase_and_an_echo_precedes_its_gyro_update():
    gyro = [0.] * 5 + [clock.HZ * clock.SCALE]
    log = [[k / 25, None, None, gyro, None, [1., 0., 0.]] for k in range(16)]
    log[0][4], log[10][4], log[15][4] = .31, 5., .42
    data, _, _ = clock.samples(log)
    np.testing.assert_array_equal(data["phase"], [0, 1, 2, 3])
    np.testing.assert_array_equal(data["usable"], [True, False, False, True])
    np.testing.assert_allclose(data["angle"], [0., 5., 10., 15.])
    np.testing.assert_allclose(data["early"], [0., 0., 5., 10.])
    assert clock.gap([]) == 84.


def test_withheld_obstacle_cannot_steer_the_path_it_checks():
    data = dict(angle=np.array([24., 0., -38.]), usable=np.ones(3, bool),
                phase=np.array([0, 1, 2]), echo=np.array([.41, 2., 2.]))
    data.update(plus=data["angle"], minus=data["angle"], early=data["angle"])
    info, checks = clock.sector({}, data, 0.)
    assert info["full"] < 0. and checks[0]["dense"] == checks[0]["sparse"] == 0.
    assert checks[0]["dense_cm"] > 2.
    assert checks[1]["dense"] == info["full"] and checks[1]["sparse"] == 0.
    assert checks[3]["dense_cm"] is None
    assert clock.intrusion(np.array([[-.1, 0.]]), .24) == 0.
