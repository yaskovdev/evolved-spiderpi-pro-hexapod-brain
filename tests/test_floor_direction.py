import math
from functools import partial

import numpy as np
import pytest

from robot import direction_audit, floor_direction, late_audit

SPEEDS = .188, .160, .088


def test_same_physical_velocity_cap_on_rotation_and_slowdown():
    command = np.array([.7, .5, 0.])
    for method, expected in (("floor", [.7, 0., -.5]), ("limit", [.7, .044 / .188, 0.])):
        result = floor_direction.adjust(command, -math.pi / 2, SPEEDS, method)
        np.testing.assert_allclose(result, expected, atol=1e-15)
    np.testing.assert_array_equal(command, [.7, .5, 0.])
    backwards = floor_direction.adjust(np.array([0., 0., .5]), math.pi / 2, SPEEDS, "floor")
    np.testing.assert_allclose(backwards, [0., -.044 / .160, 0.], atol=1e-15)


def test_hold_the_delivered_direction_until_the_new_demand_or_rest_arrives():
    from robot.floor_replay import live_brain

    d = floor_direction.Dispatch("floor", SPEEDS)
    pose = live_brain.Pose()
    step = np.array([.3, .1, 0.])
    d.integrate(25, pose, 1., d.zero)
    d.post(25, step, False)
    d.integrate(30, pose, 1. + math.pi / 2, d.zero)
    np.testing.assert_array_equal(d.current(32), d.zero)
    left = d.current(33)
    np.testing.assert_allclose(left, [.3, 0., -.0188 / .088], atol=1e-15)
    d.integrate(33, pose, 1. + math.pi, d.zero)
    np.testing.assert_array_equal(d.current(34), left)
    d.integrate(50, pose, 1. + math.pi, left)
    d.post(50, step, False)
    np.testing.assert_allclose(d.current(50), [.3, -.0188 / .16, 0.], atol=1e-15)
    np.testing.assert_array_equal(d.current(52), step)
    d.integrate(75, pose, 1. + math.pi, step)
    d.post(75, step, True)
    np.testing.assert_array_equal(d.current(75), step)
    assert d.current(77) is None


def test_rotating_a_side_step_forward_must_obey_the_held_near_echo():
    signal = np.ones((8, 6))
    signal[:, 2] = 0.
    signal[-1, 2:4] = [math.pi / 2, .21]
    side = np.zeros((35, 4))
    side[33:, 2] = .5
    tr = dict(queue=np.array([[25, 33, 0., 0., .5, 0.]]), action=side, signal=signal, decision=np.array([[25, 0]]))
    row = dict(stop="near", event="", pending="0")
    transform = partial(direction_audit.velocities, signal, "floor", {})
    late_audit.queue("usual", row, tr, transform=transform)
    tr["action"] = np.vstack((side, [0., .044 / .188, 0., 0.]))
    with pytest.raises(ValueError, match="missed local stop"):
        late_audit.queue("usual", row, tr, transform=transform)


def test_identical_final_request_can_be_accepted_only_on_the_longer_clock():
    q = np.array([[600., 602., 0., 0., 0., 1.]])
    full = dict(action=np.zeros((602, 4)), queue=q, decision=np.array([[600., 1., 1.]]))
    short = dict(action=full["action"][:600], queue=q, decision=np.array([[600., 1., 0.]]))
    direction_audit.deadline(full, short, "rest", "timeout")
    with pytest.raises(AssertionError):
        direction_audit.deadline(full, dict(short, decision=np.array([[600., 0., 0.]])), "rest", "timeout")
    with pytest.raises(ValueError, match="gait"):
        direction_audit.deadline(full, dict(short, action=short["action"][:-1]), "rest", "timeout")
