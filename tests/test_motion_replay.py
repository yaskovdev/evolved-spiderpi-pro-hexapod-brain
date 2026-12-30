import numpy as np

from robot import motion_inputs, motion_replay
from robot.floor_replay import live_brain


def test_body_displacement_is_in_its_own_first_axes_across_the_wrap():
    pose = np.array([[2., 3., 180.], [1.8, 3.4, -170.]])
    np.testing.assert_allclose(motion_replay.local(pose), [[0., 0., 0.], [.2, -.4, 10.]])


def test_no_estimated_tag_or_fix_after_the_walk():
    tags = np.array([[1., 0., 0., 0., 0.], [1.05, 1., 170., 220., 90.], [4., 1., 170., 220., 90.]])
    track = motion_inputs.body_track(tags)
    np.testing.assert_allclose(track[0], [1.05, 170 * .001934 + .1004, -220 * .001934 + .0145, 8.4])
    assert motion_replay.interval(track, 99)[1] == "after_walk"
    assert motion_replay.interval(track[1:], 102)[1] == "missing_fix"
    np.testing.assert_equal(motion_replay.interval(track, 100)[0], track)


def test_elapsed_blend_leaves_no_velocity_at_zero_time_and_agrees_on_full_ticks():
    p, historical = live_brain.Pose(), live_brain.Pose()
    cmd = (0., 1., 0.)
    p.walked(cmd, 0., 0., 0., elapsed=True)
    np.testing.assert_array_equal(p.velocity, historical.velocity)
    p.walked(cmd, 0., 0., .2, elapsed=True)
    historical.walked(cmd, 0., 0., .2)
    np.testing.assert_allclose(p.pos, historical.pos)
    p.walked(cmd, 0., 0., .04, elapsed=True)
    historical.walked(cmd, 0., 0., .04)
    assert p.pos[0] < historical.pos[0]


def test_logged_motor_targets_reproduce_a_gait_without_a_furniture_seed():
    from robot.return_body import Body, Room, pulses

    start = dict(dx=3., dy=0., heading=0.)
    a, b = (Body(Room(start, 309000, "clear", "ordinary")) for _ in range(2))
    for command in ((0., 0., 0.), (.3, -.2, .5), (.6, .8, 0.)):
        a.walk(command)
        b.actuate(pulses(a.previous))
    np.testing.assert_array_equal(b.frames, a.frames)
