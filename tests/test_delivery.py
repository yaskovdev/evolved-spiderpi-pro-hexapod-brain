import numpy as np
import pytest

from robot import delivery_audit, delivery_trial, echo_clock, region_report, return_body, return_scan
from spider import world2d


def test_last_takes_the_final_pose_even_on_loss_and_starts_over_for_the_second_sweep():
    buffer = delivery_trial.Last()
    seconds = 13
    signal = np.zeros((seconds * return_scan.RATE + 1, 6))
    signal[:, 0] = np.arange(len(signal)) * .002
    signal[:, 3] = .8
    signal[2 * return_scan.RATE, 3] = world2d.SONAR_MAX
    original = signal.copy()
    action = np.zeros((seconds * return_body.HZ, 4))
    for first in (1, 8):
        buffer.clear()
        action[first * return_body.HZ:(first + 5) * return_body.HZ, 3] = 1
        start = 1 + first * return_scan.RATE
        samples = signal[start:start + return_scan.BLOCK, :4]
        for row in samples:
            buffer.append(row)
        scan = return_scan.Scan("region", None)
        scan.buffer = buffer
        scan.distance[0] = 1.2
        scan.route_points(0, 0., 0.)
        assert scan.used == (4 if first == 1 else 5)
        np.testing.assert_array_equal(np.asarray(buffer)[4::5], samples[4::5])
    delivery = np.asarray(buffer.delivered)
    view = delivery_audit.chooser(dict(signal=signal, action=action), delivery)
    np.testing.assert_array_equal(signal, original)
    np.testing.assert_array_equal(view["signal"][::5], original[::5])
    delivery[5] = delivery[4]
    with pytest.raises(AssertionError):
        delivery_audit.chooser(dict(signal=signal, action=action), delivery)


def test_local_stop_still_needs_a_close_echo_between_decisions():
    action = np.zeros((return_body.HZ + echo_clock.EVERY, 4))
    action[return_body.HZ:, 1] = .3
    signal = np.ones((return_scan.RATE + 2, 6))
    signal[-1, 3] = .22
    track = dict(signal=signal, action=action)
    delivery_audit.local_stop(dict(stop="near"), track, 24)
    signal[-1, 3] = signal[-2, 3]
    with pytest.raises(ValueError, match="unexplained local stop"):
        delivery_audit.local_stop(dict(stop="near"), track, 24)


def test_forced_lowering_is_not_the_tail_of_a_long_walk_but_an_early_stop_is():
    def trace(seconds):
        steps = seconds * return_body.HZ
        return dict(action=np.zeros((steps, 4)), belly=np.zeros((steps + return_body.HZ * 4) * region_report.STEPS))

    pilot, long = trace(24), trace(40)
    pilot["belly"][-1] = 1
    assert not delivery_audit.clock(long, pilot, dict(stop="rest"), dict(stop="timeout"))
    stop = dict(stop="rest", hit="1")
    with pytest.raises(AssertionError):
        delivery_audit.clock(trace(24), pilot, stop, stop)
    with pytest.raises(ValueError, match="early stop"):
        delivery_audit.clock(long, pilot, stop, stop)


def test_different_motion_without_a_changed_route_is_rejected():
    def trace(side):
        action = np.zeros((200, 4))
        action[175:, 2] = side
        return dict(action=action, initial=np.zeros(2), q=np.ones((201, 3)), signal=np.ones((41, 6)),
                    decision=np.zeros((8, 18)), touch=np.zeros(4000), belly=np.zeros(4000), detection=np.zeros((8, 9)))

    straight = dict(goal="0", bend="0.0", new_goal="", new_bend="", mark_tick="50")
    bend = dict(straight, bend="0.24")
    assert delivery_audit.branch(trace(0.), trace(.3), straight, bend) == (175, 175)
    with pytest.raises(ValueError, match="motion changed"):
        delivery_audit.branch(trace(0.), trace(.3), straight, straight)
