from types import SimpleNamespace

import numpy as np

from robot import fork_replay as forks
from robot.mat_replay import reading
from spider import mat_slam, world2d


def test_conditional_maps_receive_the_same_new_look_without_mutating_each_other_or_the_prior():
    base = mat_slam.MatSlam(1, 3, confirm=1, belief=False)
    base(reading(0, [0., 0.], 0., distance=1.), forks.empty(base))
    base.p[0, 0, 0] += 0.25
    prior = base.mean.copy()
    choices = {("which", 0): [SimpleNamespace(mark=0), SimpleNamespace(mark=None)]}
    pair = forks.fork(base, reading(1, [1., 0.], 0., distance=1.), choices)
    assert pair.new.known.sum() == 2 and pair.old.known.sum() == 1
    assert pair.old.mean[0, 0] < 0.1 and pair.new.mean[0, 0] == 1.
    old, new = pair.old.p.copy(), pair.new.p.copy()
    forks.advance(pair, reading(2, [1.1, 0.], 0., distance=0.91))
    assert pair.old.which["which"][0] == 0 and pair.new.which["which"][0] == 1
    assert not np.array_equal(pair.old.p, old) and not np.array_equal(pair.new.p, new)
    assert not np.shares_memory(pair.old.p, pair.new.p)
    np.testing.assert_array_equal(base.mean, prior)


def test_predicted_echoes_include_sensor_offset_and_side_rays_but_not_the_true_room_size():
    angles = np.radians([0., 45., 90., -45., 180.])
    pos = np.array([[0.8, -0.3], [-0.5, 0.7]])
    half = np.array([2.6, 2.5])
    reference = np.repeat(half[:, None] - world2d.SONAR_X, 4, axis=1)
    predicted = forks.forecast(reference, pos, angles)
    for j, angle in enumerate(angles):
        actual = world2d.nearest_hit(pos, np.full(2, angle), half, np.zeros((2, 1, 2)), np.zeros((2, 1)),
                                     world2d.SONAR_RAYS[-1])
        np.testing.assert_allclose(predicted[:, j], actual)


def test_no_vote_from_missing_calibration_a_lost_echo_or_equal_predictions():
    reference = np.array([[4., 2., 2., 2.]])
    a, b = [forks.forecast(reference, np.array([[x, 0.]]), forks.CARDINAL) for x in (0., 1.)]
    assert not np.isfinite(a[0, 0])
    result, lead, _ = forks.decide((a, b), np.array([[1., 2., 4., 2.]]))
    assert result[0] == "open" and lead[0] == 0.
    assert forks.decide((a, a), np.ones((1, 4)))[0][0] == "open"
