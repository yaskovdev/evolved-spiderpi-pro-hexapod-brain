import math

import numpy as np
import pytest

from robot import path_correction, return_body, return_scan, return_walk, visual_route
from spider import forage2d, sonar_route, step_guard, world2d


def test_force_points_away_with_inverse_cube_weight_and_stops_translation_on_a_sharp_turn():
    point = np.array([.15, 0.])
    sites = np.array([[.05, 0., 1.], [.15, .2, .5], [2., 0., 1.], [.15, 0., 1.]])
    assert path_correction.rotation(point, sites) == pytest.approx(-math.atan(.5 / 8))
    for sign in (-1, 1):
        action = np.array([0., .5, 0.])
        angle, turn = path_correction.adjust(action, return_walk.SPEEDS, np.array([[.4, .2 * sign, 1.]]))
        assert turn and angle == -sign * math.pi / 4
        np.testing.assert_array_equal(action, [-sign, 0., 0.])


def test_blind_zone_memory_follows_odometry_decays_and_expires_without_counting_repeats():
    history = [(0., np.array([[.5, .1]])), (1., np.array([[.501, .1]]))]
    pose = np.array([.3, .1])
    recent = path_correction.recent(history, 3., pose, math.pi / 2)
    np.testing.assert_allclose(recent, [[0., -.201, .5]], atol=1e-12)
    assert not len(path_correction.recent(history, 6., pose, math.pi / 2))


def test_stale_sector_is_not_a_new_vote_and_turns_still_collect_readings():
    o = dict(time=1., heading=[.43], pos=[np.zeros(2)], frame_fresh=[True], frame_age=[.1],
             walls=[np.full(7, forage2d.WALL_REACH)])
    o["walls"][0][2] = .55
    for arm in ("repel", "remember"):
        o.update(time=1., frame_age=[.1])
        rule = path_correction.Correction(arm, return_walk.SPEEDS)
        turn = np.array([.3, 0., 0.])
        rule(o, turn)
        np.testing.assert_array_equal(turn, [.3, 0., 0.])
        o.update(time=2., frame_age=[.51])
        step = np.array([0., .5, 0.])
        rule(o, step)
        assert step[1] == (0. if arm == "remember" else .5)


def test_slot_posts_in_sensors_and_physics_agree_even_when_silent():
    room = return_body.Room(dict(dx=.9, dy=0., heading=0.), 310000, "slot", "silent")
    body = return_body.Body(room)
    poles = np.array([body.d.geom(f"arena_leg{i}").xpos[:2] for i in range(2)])
    np.testing.assert_allclose(room.centres[0, :-1], poles)
    assert poles[0, 1] * poles[1, 1] < 0 and abs(poles[0, 1] - poles[1, 1]) == pytest.approx(.78)


def test_clipped_sector_spans_the_unresolved_depth_but_a_missing_one_is_unknown():
    walls = np.full(7, forage2d.WALL_REACH)
    walls[1] = np.nan
    walls[2:4] = forage2d.WALL_NEAR[2:4]
    points = visual_route.sites(walls).reshape(3, 2, 2)
    np.testing.assert_allclose(np.linalg.norm(points[0], axis=1), world2d.RADIUS)
    depths = np.linalg.norm(points - [forage2d.CAMERA_X, 0.], axis=2)
    np.testing.assert_allclose(depths, np.linspace(step_guard.LEG_EDGE[2:4], walls[2:4], 3))


def test_past_sector_moves_into_shifted_goal_axes_when_it_leaves_the_view():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[return_scan.RATE - 1, 2] = math.pi / 2
    samples[-1, 1] = .2
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    walls[0, 3] = .8
    assert not len(visual_route.grid(samples, walls, math.pi / 2, False))
    remembered = visual_route.grid(samples, walls, math.pi / 2, True)
    np.testing.assert_allclose(remembered, [[.7, 0., .25]], atol=1e-12)


def test_detour_uses_worst_intrusion_not_the_number_of_reports_and_keeps_sonar_cost():
    echoes = np.array([[.55, .12], [.42, .41]])
    bend, value = sonar_route.best_route(1., np.column_stack((echoes, np.ones(len(echoes)))))
    scores = visual_route.costs(1., echoes, np.empty((0, 3)))
    assert sonar_route.OFFSETS[scores.argmin()] == bend < 0.
    assert scores.min() == pytest.approx(value)
    camera = np.column_stack((echoes, np.ones(len(echoes))))
    np.testing.assert_allclose(visual_route.costs(1., echoes, camera), scores)
    np.testing.assert_allclose(visual_route.costs(1., np.empty((0, 2)), camera), scores)
    behind = np.array([[-.1, 0., 1.]])
    assert visual_route.costs(1., np.empty((0, 2)), behind)[0] == pytest.approx(1.)
