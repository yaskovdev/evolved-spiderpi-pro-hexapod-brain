import math

import numpy as np
import pytest

from robot import path_correction, return_body, return_walk
from spider import forage2d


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
