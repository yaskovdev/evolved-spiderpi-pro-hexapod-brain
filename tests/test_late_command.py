import numpy as np
import pytest

from robot import late_audit, late_command


def test_delayed_turn_then_side_step_then_repeat_switches_to_treading_only_on_timeout():
    turn, step = np.array([.6, 0., 0.]), np.array([.5, 0., -.4])
    for clock in ("hold", "tread"):
        d = late_command.Dispatch(clock)
        d.post(25, turn, False)
        np.testing.assert_array_equal(d.current(32), 0.)
        np.testing.assert_array_equal(d.current(33), turn)
        d.post(50, step, False)
        np.testing.assert_array_equal(d.current(51), turn)
        np.testing.assert_array_equal(d.current(52), step)
        assert d.event is None
        d.post(75, step, False)
        assert d.event == 75
        np.testing.assert_array_equal(d.current(76), step)
        for k in range(77, 95):
            np.testing.assert_array_equal(d.current(k), step if clock == "hold" else 0.)
        np.testing.assert_array_equal(d.current(95), step)
        d.post(100, turn, True)
        np.testing.assert_array_equal(d.current(101), step)
        assert d.current(102) is None


def test_stop_on_a_held_close_echo_when_forward_demand_arrives_between_polls():
    row = dict(stop="near", event="", pending="0")
    signal = np.ones((7, 6))
    signal[-1, 3] = .21
    track = dict(queue=np.array([[25, 33, 0., 1., 0., 0.]]), signal=signal, action=np.zeros((33, 4)),
                 decision=np.array([[25, 0]]))
    late_audit.queue("usual", row, track)
    track["action"] = np.vstack((track["action"], [0., 1., 0., 0.]))
    with pytest.raises(ValueError, match="missed local stop"):
        late_audit.queue("usual", row, track)


def test_pending_rest_cannot_beat_a_local_stop_during_the_late_decision():
    step = np.array([0., 1., 0.])
    d = late_command.Dispatch("hold")
    d.post(25, step, False)
    d.post(50, step, True)
    np.testing.assert_array_equal(d.current(55), step)
    assert d.current(70) is None
    row = dict(stop="near", event="50", pending="1")
    a = np.zeros((55, 4))
    a[33:, :3] = step
    signal = np.ones((12, 6))
    signal[-1, 3] = .24
    track = dict(queue=np.array(d.log), action=a, decision=np.array([[25, 0], [50, 0]]), signal=signal)
    late_audit.queue("hold", row, track)
    with pytest.raises(ValueError, match="premature rest"):
        late_audit.queue("hold", dict(row, stop="rest", pending="0"), track)
    delivered = dict(track, signal=np.ones((15, 6)), action=np.vstack((a, a[-15:])))
    requested = late_audit.queue("hold", dict(row, stop="rest", pending="0"), delivered)
    np.testing.assert_array_equal(requested[50:, :3], 0.)
    np.testing.assert_array_equal(delivered["action"][50:, 1], 1.)


def test_rest_asked_at_the_deadline_is_not_accepted_before_delivery():
    q = np.zeros((24, 6))
    q[:, 0] = np.arange(1, 25) * 25
    q[:, 1] = q[:, 0] + 2
    q[0, 1] = 33
    q[-1, 5] = 1
    row = dict(stop="timeout", event="", pending="1")
    trace = dict(queue=q, action=np.zeros((600, 4)), signal=np.ones((121, 6)), decision=q[:, [0, 2]])
    late_audit.queue("usual", row, trace)
    with pytest.raises(ValueError, match="mislabelled rest"):
        late_audit.queue("usual", dict(row, pending="0"), trace)


def test_odometry_splits_at_command_change_between_sonar_polls():
    from robot.floor_replay import live_brain

    step, zero = np.array([0., .6, 0.]), np.zeros(3)
    command = np.array([zero, zero, step, step, step])
    pose = live_brain.Pose()
    pose.walked(zero, 0., .02, .08, elapsed=True)
    pose.walked(step, .02, .05, .12, elapsed=True)
    signal = np.zeros((2, 6))
    signal[1, :3] = *pose.pos, .05
    trace = dict(signal=signal, action=command, yaw=np.arange(5) * .01)
    late_audit.odometry(trace)
    signal[1, :2] = 0.
    with pytest.raises(AssertionError):
        late_audit.odometry(trace)
