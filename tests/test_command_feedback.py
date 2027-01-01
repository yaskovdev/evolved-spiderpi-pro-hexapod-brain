import numpy as np
import pytest

from robot import command_feedback
from robot.floor_replay import live_brain


def walk(estimate, tick, change):
    step = np.array([0., 1., 0.])
    queue = command_feedback.Dispatch("usual", tape=[(tick, 9), (1, 3)], delays="ordinary", estimate=estimate)
    pose = live_brain.Pose()
    action = np.zeros(3)
    positions, commands = [], []
    for k in range(56):
        if not k % 5:
            queue.integrate(k, pose, k / 100., action)
            positions.append(pose.pos.copy())
        if k in (25, 50):
            queue.post(k, -step if k == 50 and change else step, False)
        current = queue.current(k)
        if not np.array_equal(current, action):
            queue.integrate(k, pose, k / 100., action)
        queue.yaw.append(k / 100.)
        action = current
        commands.append(action)
    return np.array(positions), np.array(commands)


@pytest.mark.parametrize("estimate", ["issued", "fixed", "reply"])
def test_hidden_gait_tick_does_not_split_estimated_motion(estimate):
    a, x = walk(estimate, 6, True)
    b, y = walk(estimate, 8, True)
    assert not np.array_equal(x, y)
    np.testing.assert_array_equal(a, b)


def test_only_position_changes_with_the_feedback_clock():
    issued, actions = walk("issued", 6, True)
    applied, actual = walk("applied", 6, True)
    reply, told = walk("reply", 6, True)
    np.testing.assert_array_equal(actual, actions)
    np.testing.assert_array_equal(told, actions)
    assert issued[6, 0] > applied[6, 0] == reply[6, 0] == 0.
    assert issued[7, 0] > applied[7, 0] > reply[7, 0] > 0.


def test_steering_changes_only_the_copy_credited_at_the_reply():
    from robot import feedback_audit

    step, side = np.array([0., 1., 0.]), np.array([0., 0., 1.])
    traces = {}
    for source in command_feedback.SOURCES:
        d = command_feedback.Dispatch("usual", tape=[(6, 10), (1, 3)], delays="ordinary", estimate=source)
        pose = live_brain.Pose()
        points, actions = [], []
        for k in range(66):
            if not k % 5:
                d.integrate(k, pose, 0., d.current(k))
                points.append(pose.pos.copy())
            if k in (25, 50):
                d.post(k, step if k == 25 else -step, False, proposal=side)
            d.yaw.append(0.)
            actions.append(d.current(k))
        decision = np.zeros((2, 18))
        decision[:, 13:16] = side
        t = dict(action=np.array(actions), signal=np.zeros((len(points), 6)), yaw=np.array(d.yaw),
                 queue=np.array(d.log), decision=decision)
        np.testing.assert_allclose(feedback_audit.positions(t, [35, 53], source), points, atol=1e-14)
        np.testing.assert_array_equal(t["action"][31:51], np.tile(step, (20, 1)))
        np.testing.assert_array_equal(t["action"][51:], np.tile(-step, (15, 1)))
        traces[source] = np.array(points)
    assert not traces["zero"].any()
    assert not traces["prior"][:11].any() and traces["prior"][11, 0] > 0.
    assert not traces["intent"][:, 0].any() and traces["intent"][8, 1] > 0.
    assert not traces["copy"][:8].any() and traces["copy"][8, 0] > 0.


def test_origin_error_keeps_a_fictitious_step_during_search():
    from robot import feedback_audit

    q, d = np.zeros((76, 7)), np.zeros((2, 18))
    q[:, 3] = 1.
    d[0, 14] = 1.
    t = dict(queue=np.array([[25, 31, 1., 0., 0., 0.], [50, 51, 0., 1., 0., 0.]]),
             signal=np.zeros((16, 6)), action=np.zeros((75, 4)), decision=d, q=q, yaw=np.zeros(75),
             touch=np.zeros(1500))
    r = feedback_audit.travel(dict(disc_tick=""), t, np.array([[6, 7], [1, 2]]), "ordinary", copy=True)
    assert r["samples"] == 1 and r["origin"]["intent"] > r["intent"] > 0.
    assert r["origin"]["copy"] == r["copy"] > r["prior"] == r["zero"] == 0.


def test_long_delay_follows_translation_even_for_repeat_and_does_not_recur():
    d = command_feedback.Dispatch("usual", tape=[(7, 8), (1, 2), (2, 3)], delays="hold", estimate="reply")
    step = np.array([0., .4, 0.])
    d.post(25, step, False)
    d.post(50, step, False)
    assert (d.event, d.due, d.switch) == (50, 70, 71)
    d.post(75, step, True)
    np.testing.assert_array_equal(d.current(76), step)
    assert d.current(77) is None and d.switch == 78


def test_fixed_path_replay_uses_initial_axes_and_excludes_either_kind_of_contact():
    from robot import feedback_audit

    tape = np.array([[6, 7], [1, 2], [2, 3]])
    queue = np.array([[25, 31, 0., 1., 0., 0.], [50, 51, 0., 1., 0., 0.]])
    q = np.zeros((76, 7))
    q[:, [3, 6]] = np.sqrt(.5)
    t = dict(queue=queue, q=q, signal=np.zeros((16, 6)), action=np.zeros((75, 4)), yaw=np.zeros(75),
             touch=np.zeros(1600))
    pose = live_brain.Pose()
    for ticks in (4, 5, 5, 5):
        pose.walked([0., 1., 0.], 0., 0., ticks / 25, elapsed=True)
    q[50, 1] = pose.pos[0]
    q[75, 1] = 2.
    r = feedback_audit.travel(dict(disc_tick="1500"), t, tape, "ordinary")
    assert r["samples"] == 1 and r["applied"] == pytest.approx(0.)
    assert r["issued"] > r["applied"]
    t["touch"][1000] = 1
    assert feedback_audit.travel(dict(disc_tick=""), t, tape, "ordinary")["reason"] == "no_sample"


def test_travel_bootstrap_keeps_empty_cells_but_never_counts_an_exclusion_as_zero_error():
    from robot import feedback_report, placement_trial

    def pair(cell, a, b):
        return dict(fixed=dict(cell=cell, rms_cm=a), reply=dict(cell=cell, rms_cm=b))

    batch = [pair(0, "8", "4"), pair(0, "", ""), pair(1, "4", "2"), pair(1, "6", "3")]
    weights = np.eye(3, len(placement_trial.CELLS))
    change = feedback_report.travel(batch, "fixed", "reply", weights)
    assert change["n"] == 3 and change["resamples"] == 2
    assert change["delta_cm"] == -3. and change["reduction"] == .5
    assert (change["low_cm"], change["high_cm"]) == pytest.approx((-3.9625, -2.5375))
