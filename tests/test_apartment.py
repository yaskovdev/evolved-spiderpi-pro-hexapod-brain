import math

import mujoco
import numpy as np

from robot import apartment, echo_room, echo_step, return_body, return_scan
from spider import step_guard, world2d


def room(layout="patch", condition="ordinary"):
    return apartment.Apartment(dict(dx=-1., dy=-.20, heading=180.), np.array([.64, -1.5]), .002,
                               314000, layout, condition)


def test_watch_has_no_physical_wall_and_furniture_uses_start_not_resting_disc():
    patch, pilot = room(), room("pilot")
    p = np.array([-.8, -.50])
    assert pilot.outside(p) and not patch.outside(p)
    assert patch.outside(np.array([-.8, -.70]))
    a, b = return_body.Body(pilot), return_body.Body(patch)
    np.testing.assert_array_equal(a.d.qpos, b.d.qpos)
    np.testing.assert_allclose(a.d.geom("mat").xpos[:2], [-1., -.20])
    np.testing.assert_allclose(a.d.geom("arena_foot0").xpos[:2], echo_room.FEET[0] * [.002, -.002] - [1.64, -1.30])
    np.testing.assert_allclose(a.d.geom("arena_box0").xpos[:2], [.462 - 1.64, -.575 + 1.30])
    assert a.echo() == b.echo() == world2d.SONAR_MAX


def test_blind_keeps_a_physical_leg_and_burst_uses_the_moving_mat_for_four_seconds(monkeypatch):
    blind = room(condition="blind")
    body = return_body.Body(blind)
    assert blind.hidden.all() and blind.sound(body, 5) == 2.
    body.d.qpos[:2] += body.d.geom("arena_foot1").xpos[:2] - body.d.geom("lf_foot").xpos[:2] - [.01, 0.]
    body.d.qvel[:] = 0.
    mujoco.mj_forward(body.m, body.d)
    body.contacts()
    assert body.touch[0] and body.obstacle.startswith("foot")

    burst = room(condition="burst")
    b = return_body.Body(burst)
    monkeypatch.setattr(b, "echo", lambda: 1.8)
    assert burst.sound(b, 5) == 1.8
    b.d.qpos[25:27] = [.4, .2]
    assert burst.sound(b, 10) == .43
    b.d.qpos[25:27] = 0.
    monkeypatch.setattr(b, "echo", lambda: .22)
    assert burst.sound(b, 15) == .22
    monkeypatch.setattr(b, "echo", lambda: 1.8)
    assert burst.sound(b, 105) == .43 and burst.sound(b, 110) == 1.8


def test_missing_evidence_slows_but_does_not_block_and_fast_travel_can_reverse_clearance():
    check = echo_step.Check("look")
    for r in (0., np.nan, world2d.SONAR_MAX):
        check.observe((0., 0., 0., r))
    command = np.array([.1, .5, -.2])
    check.adjust(np.zeros(3), command)
    np.testing.assert_array_equal(command, [.1, .25, -.1])
    assert check.trigger is None and not check.declined
    points = np.array([[.39, 0., step_guard.RADIUS]])
    step = np.array([0., .5, 0.])
    assert step_guard.clearance(points, np.zeros(3), *step) > 0.
    assert not echo_step.admissible(points, np.zeros(3), step)
    shorter = echo_step.alternative(points, np.zeros(3), step)
    assert echo_step.admissible(points, np.zeros(3), shorter) and 0. < shorter[1] < .5


def test_probing_never_forgets_the_trigger_when_subsequent_ticks_miss():
    for arm in ("look", "wait"):
        check = echo_step.Check(arm)
        check.observe((0., 0., math.pi, .22))
        for i in range(4):
            if i:
                for _ in range(return_scan.RATE):
                    check.observe((0., 0., math.pi, world2d.SONAR_MAX))
            command = np.array([0., .5, 0.])
            check.adjust(np.zeros(3), command)
            assert not command[1:].any()
            if i < 3:
                assert not check.declined
                assert np.sign(command[0]) == (np.sign(echo_step.LOOK[i]) if arm == "look" else 0.)
        assert check.declined
