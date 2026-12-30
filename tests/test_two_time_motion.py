import math

import numpy as np
import pytest

from robot import two_time_motion as motion


def test_static_point_moves_back_then_right_in_the_new_body_frame():
    point = np.array([[1.1, .2]])
    np.testing.assert_allclose(motion.transport(point, np.array([.1, .05, 90.])), [[.15, -1.]])
    np.testing.assert_allclose(motion.transport(motion.POINTS, np.array([0., 0., -90.]))[1],
                               [0., 1.1], atol=1e-12)


def test_client_interpolates_across_wrap_and_never_extrapolates_or_uses_the_pending_command():
    prev = dict(sent_time=1.2, sent_pos=[.4, .1], sent_heading=math.radians(170))
    now = dict(time=2., pos=[0., .1], heading=math.radians(-170), frame_age=.3)
    np.testing.assert_allclose(motion.client(prev, now, .4), [.2, 0., 10.], atol=1e-12)
    assert motion.client(prev, now, .81) is None
    assert motion.client(None, now, .01) is None


def test_gait_includes_only_samples_logged_by_each_cut_and_cannot_extend_past_the_end():
    ticks = np.array([.1, .2, .3, .4])
    poses = np.array([[0., 0., 0.], [1., 0., 90.], [1., 1., 96.], [1., 2., 98.], [2., 2., 3.]])
    now = dict(time=.35, frame_age=.1)
    moves, a, b = motion.estimates(ticks, poses, None, now, .35, .1)
    assert (a, b) == (1, 3)
    np.testing.assert_allclose(moves["gait"], [2., 0., 8.], atol=1e-12)
    np.testing.assert_allclose(moves["turn"], [0., 0., 8.])
    assert motion.estimates(ticks, poses, None, now, .41, .1)[0]["gait"] is None
    assert motion.estimates(ticks, poses, None, now, .25, .1)[0]["gait"] is None


def test_same_phone_fix_cannot_supply_two_times_or_bridge_a_gap():
    track = np.array([[1., 0., 0., 0.], [1.2, .1, 0., 0.]])
    assert motion.reference(track, .002, np.inf, .98, 1.04)[3] == "unordered"
    assert motion.reference(track, .002, np.inf, 1., 1.13)[3] == "no_fix"
    floor = motion.reference(track, .002, np.inf, 1.01, 1.18)[0]
    high = motion.reference(track, .002, 1.8, 1.01, 1.18)[0]
    assert floor[0] == pytest.approx(.1)
    assert high[0] == pytest.approx(.1 * (1. - .16 / 1.8))


def test_pair_resampling_keeps_both_walks_and_does_not_double_a_single_member():
    values = np.repeat([[0.], [10.], [14.]], len(motion.MODELS), axis=1)
    samples = motion.resample(["a1", "b1", "b2"], values, True)
    assert set(samples[:, 0]) == {5., 10., 14.}
