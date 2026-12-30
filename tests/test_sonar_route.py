from types import SimpleNamespace

import numpy as np

from spider import belief_return, forage2d, mat_slam, sonar_route, world2d


def test_silent_post_is_still_solid_and_still_hides_the_disc(monkeypatch):
    monkeypatch.setattr(forage2d, "MISS", 0.)
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", np.pi)
    seeds = range(6100, 6164)
    normal, silent, clear = [belief_return.Room(seeds, layout, errors)
                             for layout, errors in (("post", "persistent"), ("post", "silent"), ("clear", "silent"))]
    for room in (normal, silent, clear):
        room.body.heading[:] = 0.
        room.centres[:, 0, 1] = 0.
        room.body.centres = room.centres
    a, b, c = (room.observe(0) for room in (normal, silent, clear))
    np.testing.assert_array_equal(b[0], c[0])
    assert np.any(a[0] < b[0])
    for k in range(1, 5):
        np.testing.assert_array_equal(a[k], b[k])
    assert not b[2].any() and c[2].any()
    command = np.tile([0., 1., 0.], (len(seeds), 1))
    for _ in range(45):
        np.testing.assert_array_equal(normal.body.move(command), silent.body.move(command))
        clear.body.move(command)
    np.testing.assert_array_equal(normal.body.pos, silent.body.pos)
    assert np.any(clear.body.pos[:, 0] > silent.body.pos[:, 0] + .1)


def test_route_uses_the_old_sonar_origin_and_the_whole_segment():
    # The robot has since moved and faces north. A site to the left of the direct path calls for going right.
    samples = np.array([[.90, 1.9, np.pi / 2, .55], [1., 2., 0., np.nan], [1., 2., 0., world2d.SONAR_MAX]])
    points = sonar_route.arcs(samples, 1., 2., np.pi / 2)
    np.testing.assert_allclose(points[2, :2], [.565, .10])
    assert len(points) == 5
    b = sonar_route.route(1.2, points)
    assert b < 0 and b == sonar_route.route(1.2, np.repeat(points, 6, axis=0))
    assert sonar_route.route(1.2, points * [1., -1., 1.]) == -b
    assert sonar_route.route(1.2, points[:0]) == 0.
    assert sonar_route.route(1.2, np.array([[1.7, 0., .3]])) == 0.


def test_only_the_route_can_see_the_flank_echo_after_the_same_turn():
    slam = mat_slam.MatSlam(1, 1)
    slam.known[:] = True
    slam.mean[0, 4] = 1.
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=slam)
    teacher = SimpleNamespace(memory=memory)
    rules = [sonar_route.Policy(1, arm, (.188, .16, .088)) for arm in ("centre", "sweep")]
    previous = np.zeros((1, 3))
    o = dict(alive=np.ones(1, bool), heading=memory.heading, pos=memory.pos, sonar_fresh=np.ones(1, bool))
    for t, angle in enumerate([0., *sonar_route.LOOKS]):
        memory.heading[:] = angle
        o["reading"] = np.array([.39 if t == 3 else world2d.SONAR_MAX])
        a, b = [rule.decide(o, teacher, previous, np.zeros((1, 4)))[0] for rule in rules]
        if t < len(sonar_route.LOOKS):
            np.testing.assert_array_equal(a, b)
            assert not a[0, 1:].any()
        previous = a
    assert rules[0].offset[0] == 0. and rules[1].offset[0] < 0.
    assert a[0, 2] == 0. and b[0, 2] < 0.


def test_brake_reduces_a_risky_command_without_cancelling_the_turn():
    for echo, expected in ((.31, .5), (.25, .25), (.20, 0.)):
        command = np.array([.1, .5, 0.])
        sonar_route.brake(command, np.zeros(3), echo)
        np.testing.assert_array_equal(command, [.1, expected, 0.])
