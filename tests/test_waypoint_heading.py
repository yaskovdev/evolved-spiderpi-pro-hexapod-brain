import math

import numpy as np
import pytest

from robot import heading_audit, staged_trial, waypoint_heading
from spider import sonar_route

SPEEDS = (.188, .16, .088)


def setup_scan(arm):
    scan = (staged_trial.policy(arm, SPEEDS) if arm == "spinhold" else waypoint_heading.Scan(SPEEDS, arm))
    scan.distance[0] = 1.
    scan.offset[0] = .24
    return scan


def aim(scan, angle):
    goal = (.75 + .25 * math.cos(angle), -.24 + .25 * math.sin(angle))
    command, leg = scan.steer(0, goal, 0.)
    assert leg == 0
    return command


def test_steers_along_physical_velocity_not_normalised_gait_controls():
    base, path = (aim(setup_scan(arm), .2) for arm in ("spinhold", "path"))
    assert path[0] == pytest.approx(sonar_route.turn(.2))
    assert base[0] < 0 < path[0]
    assert base[1:] == path[1:]


@pytest.mark.parametrize("arm", ["shim", "align"])
def test_rotation_has_hysteresis_and_rearms_only_at_the_next_waypoint(arm):
    scan = setup_scan(arm)
    for angle in (.8, .5):
        assert aim(scan, angle) == (sonar_route.turn(angle), 0., 0.)
    for angle in (.39, .9):
        parent = "path" if arm == "align" else "spinhold"
        assert aim(scan, angle) == aim(setup_scan(parent), angle)
    scan.leg[0] = 1
    command, leg = scan.steer(0, (.25, -.55), 0.)
    assert leg == 1 and command == (-1., 0., 0.)


def test_a_small_initial_turn_consumes_the_opportunity_even_if_the_error_later_grows():
    scan = setup_scan("shim")
    for angle in (-.7, -1.):
        assert aim(scan, angle) == aim(setup_scan("spinhold"), angle)


def test_no_heading_change_near_the_goal_or_after_the_last_bend():
    for arm in waypoint_heading.ARMS:
        scan, base = setup_scan(arm), setup_scan("spinhold")
        aim(scan, 1.)
        for leg, goal in ((0, (.35, 0.)), (2, (1., -.2))):
            scan.leg[0] = base.leg[0] = leg
            np.testing.assert_array_equal(scan.steer(0, goal, 0.)[0], base.steer(0, goal, 0.)[0])


def test_post_must_be_delivered_after_the_scan_and_strictly_before_touch_or_lowering():
    ticks = np.arange(0, 26, 5)
    post = np.array([True, True, False, True, True, True])
    np.testing.assert_array_equal(heading_audit.post_window(post, ticks, 5, 25, 300), [5])
    np.testing.assert_array_equal(heading_audit.post_window(post, ticks, 5, 25, 301), [5, 15])
    np.testing.assert_array_equal(heading_audit.post_window(post, ticks, 5, 25, None), [5, 15, 20])
