import math

import numpy as np

from robot import guard_report
from spider import forage2d, step_guard


def check(guard, t=0., *, echo=4., walls=None, heading=0., x=0., age=0., stalled=False, pan=0.,
          command=(0., 1., 0.), previous=(0., 0., 0.)):
    old = np.array([previous])
    ranges = np.full((1, 7), 2.) if walls is None else np.array([walls])
    points, stop = guard.observe(t, np.array([[x, 0.]]), np.array([heading]), [echo], ranges, old,
                                 pan=pan, age=age, stalled=stalled)
    new = np.array([[*command, -1.]])
    step_guard.apply(new, old, points, stop)
    return new[0]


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


def test_a_side_post_changes_the_sweep_on_its_own_side_and_pan_moves_the_hazard():
    walls = np.full(7, 2.)
    walls[5] = forage2d.WALL_NEAR[5]
    assert check(step_guard.StepGuard("full"), walls=walls)[2] < 0.
    np.testing.assert_array_equal(check(step_guard.StepGuard("full"), walls=walls, pan=math.radians(38)),
                                  [0., 1., 0., -1.])
    assert check(step_guard.StepGuard("full"), walls=walls[::-1])[2] > 0.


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
