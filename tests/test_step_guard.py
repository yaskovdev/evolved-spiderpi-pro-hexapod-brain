import math

import numpy as np

from robot import guard_replay, guard_report
from spider import forage2d, step_guard, world2d


def check(guard, t=0., *, echo=4., walls=None, heading=0., x=0., age=0., stalled=False, pan=0.,
          command=(0., 1., 0.), previous=(0., 0., 0.)):
    old = np.array([previous])
    ranges = np.full((1, 7), 2.) if walls is None else np.array([walls])
    points, stop = guard.observe(t, np.array([[x, 0.]]), np.array([heading]), [echo], ranges, old,
                                 pan=pan, age=age, stalled=stalled)
    new = np.array([[*command, -1.]])
    step_guard.apply(new, old, points, stop)
    return new[0]


def test_extended_sweep_includes_one_lag_and_the_braking_reserve_only_once():
    turn = -world2d.REAL_CURVE / (step_guard.TURN + world2d.REAL_TURN_SKEW)
    straight = np.array([turn, 1., 0.])

    def gap(x, quarters, previous=straight):
        return step_guard.clearance(np.array([[x, 0., step_guard.RADIUS]]), previous, *straight, quarters)

    edge = (2. + step_guard.LAG) * step_guard.FORWARD + step_guard.RADIUS
    assert gap(edge - .001, 7) > 0.
    assert gap(edge - .001, 8, np.zeros(3)) > 0.
    assert gap(edge - .001, 8) == -np.inf
    assert np.isclose(gap(edge + .001, 8), .001)


def test_extended_sweep_follows_the_turn_and_allows_escape_from_existing_contact():
    def hits(x, y, command, quarters=12):
        point = np.array([[x, y, step_guard.RADIUS]])
        return step_guard.clearance(point, np.zeros(3), *command, quarters) == -np.inf

    assert not hits(.36, .475, (1., 1., 0.), 8)
    assert hits(.36, .475, (1., 1., 0.))
    assert not hits(.36, .475, (-1., 1., 0.))
    assert hits(0., .44, (0., 0., 1.))
    assert not hits(0., .27, (0., 0., -1.))
    assert hits(0., .27, (0., 0., 1.))


def test_a_dropout_does_not_erase_an_echo_and_a_turn_leaves_the_old_obstacle_behind():
    guard = step_guard.StepGuard("full")
    assert check(guard, echo=0.29)[1] < 1.
    assert check(guard, 1., x=0.05)[1] < 1.
    assert check(guard, 2., x=0.05, heading=math.pi)[1] == 1.
    assert check(guard, 3., x=0.05)[1] == 1.


def test_clipped_sectors_are_not_free_or_permanent_and_the_stall_flag_does_not_forbid_escape():
    full = step_guard.StepGuard("full")
    walls = [2., 2., 0.63, 0.63, 0.63, 2., 2.]
    assert check(full, walls=walls)[1] == 0.
    assert check(step_guard.StepGuard("echo"), walls=walls)[1] == 1.
    assert check(full, 1.)[1] == 1.
    assert check(full, 2., stalled=True, echo=0.52)[1] == 0.
    assert check(full, 3., stalled=True, command=(0., -0.5, 0.))[1] == -0.5


def test_replay_checks_the_proposal_but_remembers_the_walk_the_robot_actually_took():
    stopped = dict(time=1., frame="first", frame_age=0., frame_fresh=True, lie=False, stalled=False,
                   command=[0., 0., 0.], walls=[2., 2., .63, .63, .63, 2., 2.], reading=4., heading=0., pos=[0., 0.])
    clear = dict(stopped, time=2., frame="second", walls=[2.] * 7, command=[0., 1., 0.])
    first, second = guard_replay.replay(1, [stopped, clear], ("narrow",), proposals=[[0., 1., 0.]] * 2)
    assert first["narrow_changed"] and first["narrow_forward"] == 0.
    # Treating the rejected first step as executed would flag no progress and veto the second.
    assert not second["narrow_changed"] and second["narrow_forward"] == 1.


def test_a_side_post_changes_the_sweep_on_its_own_side_and_pan_moves_the_hazard():
    walls = np.full(7, 2.)
    walls[5] = forage2d.WALL_NEAR[5]
    assert check(step_guard.StepGuard("full"), walls=walls)[2] < 0.
    np.testing.assert_array_equal(check(step_guard.StepGuard("full"), walls=walls, pan=math.radians(38)),
                                  [0., 1., 0., -1.])
    assert check(step_guard.StepGuard("full"), walls=walls[::-1])[2] > 0.


def test_long_memory_bridges_a_lost_view_but_expires_after_six_steps():
    for mode in ("full", "long", "span"):
        guard = step_guard.StepGuard(mode)
        check(guard, walls=[2., 2., 2., 0.70, 2., 2., 2.])
        assert (check(guard, 6., x=0.44)[1] < 1.) == (mode != "full")
        assert check(guard, 7., x=0.44)[1] == 1.


def test_only_span_remembers_the_clipped_interval_and_only_until_that_robot_sleeps():
    walls = np.full((2, 7), 2.)
    walls[:, 3] = 0.63
    pose = np.zeros((2, 2))
    prev = np.zeros((2, 3))
    pan = math.pi / 2
    for mode in ("long", "span"):
        guard = step_guard.StepGuard(mode)
        current, _ = guard.observe(0., pose, np.zeros(2), [4., 4.], walls, prev, pan=pan)
        assert (current[:, :, 2] > 0.).sum() == 2
        guard.observe(1., pose, np.zeros(2), [4., 4.], None, prev, awake=[True, False])
        after, _ = guard.observe(2., pose + [0., 0.1], np.full(2, pan), [4., 4.], None, prev)
        assert not (after[1, :, 2] > 0.).any()
        active = after[0, after[0, :, 2] > 0., :2]
        if mode == "span":
            np.testing.assert_allclose(active, [[0.18, 0.], [0.405, 0.], [0.63, 0.]], atol=1e-10)
        else:
            assert not len(active)


def test_only_narrow_unclipped_groups_outlive_the_echo_and_clipped_neighbours_count():
    walls = np.array([[0.7, 0.8, 2., 0.7, 0.63, 0.7, 2.],
                      [0.7, 0.8, 0.7, 0.8, 2., 2., 0.7]])
    for mode in ("narrow", "outside"):
        guard = step_guard.StepGuard(mode)

        def count(t, ranges=None, echo=4.):
            points, _ = guard.observe(t, np.zeros((2, 2)), np.zeros(2), [echo, echo], ranges, np.zeros((2, 3)))
            return (points[:, :, 2] > 0.).sum(axis=1).tolist()

        assert count(0., walls, 0.4) == [8, 8]
        assert count(2.1) == [7, 8]
        assert count(2.2) == [2, 1]
        assert count(6.1) == [2, 1]
        assert count(6.2) == [0, 0]


def test_outside_uses_the_current_lens_and_pan_and_does_not_clear_on_a_missing_view():
    guard = step_guard.StepGuard("outside")
    check(guard, walls=[2., 2., 2., 0.7, 2., 2., 2.])
    assert check(guard, 2., x=0.44)[1] < 1.
    assert check(guard, 3., x=0.44)[1] == 1.
    # A point 36 cm in front is outside a 30 degree pan only when measured from the lens.
    assert check(guard, 4., x=0.44, pan=math.radians(30))[1] < 1.
    assert check(guard, 5., x=0.44, walls=[np.nan] * 7, echo=1.)[1] < 1.
    assert check(guard, 6., x=0.44, heading=math.pi / 2, pan=-math.pi / 2,
                 command=(0., 0., -1.))[2] == -1.


def test_bridge_extends_only_unexpired_narrow_points_from_before_each_robots_pause():
    guard = step_guard.StepGuard("narrow")
    pause = np.full(4, -1)
    guard.extend_narrow(5, pause)
    ranges = np.tile([0.7, 0.8, 0.7, 2., 0.63, 0.7, 2.], (4, 1))

    def observe(t, walls=None):
        points, _ = guard.observe(t, np.tile([t / 100, 0.], (4, 1)), np.zeros(4), np.full(4, 0.4),
                                  walls, np.zeros((4, 3)))
        return points[:, :, 2] > 0, points[:, :, 0]

    observe(0, ranges)
    pause[:2] = [0, 6]
    active, x = observe(7)
    # Only the current echo and one remembered side point on the two paused robots.
    assert active.sum(axis=1).tolist() == [4, 4, 3, 3]
    np.testing.assert_allclose(x[:, -2], forage2d.CAMERA_X + 0.7 * np.cos(forage2d.WALL_ANGLES[5]) - 0.07)
    pause[2] = 7
    assert observe(11)[0].sum(axis=1).tolist() == [4, 4, 3, 3]
    assert observe(12)[0].sum(axis=1).tolist() == [6, 6, 6, 6]


def test_a_post_first_seen_after_the_glance_has_the_original_lifetime():
    for all_the_time in (False, True):
        guard = step_guard.StepGuard("narrow")
        guard.extend_narrow(5, None if all_the_time else np.array([0]))
        check(guard, 5., walls=[2., 2., 2., 0.7, 2., 2., 2.])
        assert (check(guard, 12., x=0.44)[1] < 1.) == all_the_time
        assert check(guard, 17., x=0.44)[1] == 1.


def test_lag_and_age_consume_clearance_without_creating_an_unasked_walk():
    assert check(step_guard.StepGuard("echo"), echo=0.355)[1] == 1.
    assert check(step_guard.StepGuard("echo"), echo=0.355, previous=(0., 1., 0.))[1] < 1.
    assert check(step_guard.StepGuard("full"), age=0.6)[1] == 0.
    np.testing.assert_array_equal(check(step_guard.StepGuard("full"), echo=0.15, command=(1., 0., 0.)),
                                  [1., 0., 0., -1.])


def test_flat_battery_is_not_charged_for_the_overdraw_on_the_last_tick():
    life = dict(start=0.7, end=0., offspring=0., spent=2.71573, taken=2.01541,
                contact_awake=111., hits=0.636027, fitness=-0.8746027)
    assert guard_report.net_energy(life) == -0.7
