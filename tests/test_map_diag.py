"""Where the frontier the brain went for lay (spider/map_diag.py)."""
import math

import numpy as np

from spider import blind_why, fast_reflex, forage2d, map_diag


def test_how_far_past_the_outline_a_point_lies():
    square = {"outline": [[0, 0], [4, 0], [4, 3], [0, 3]]}
    # The arena's start lies at (1, 1) in the flat.
    past = map_diag.past_outline([[1.0, 0.5], [-1.3, 0.0], [4.0, 3.0]], square, np.array([1.0, 1.0]))
    assert np.allclose(past, [-1.5, 0.3, math.sqrt(2)])


def test_the_frontier_it_went_for_is_summed_a_cell_awake(monkeypatch):
    monkeypatch.delenv("SPIDER_FLAT", raising=False)
    a, b = 0.05, 0.05 + fast_reflex.CELL
    # (time, awake, x, y, what the map held there): asleep or with no frontier it went for none.
    goals = [(0.0, 1, a, a, 0.0), (0.5, 1, a, a, 0.0), (1.0, 0, b, a, 0.0), (1.5, 1, np.nan, np.nan, np.nan),
             (2.0, 1, b, a, -1.0)]
    centres, seconds, outside = map_diag.pursued(goals, np.zeros((1, 2)))
    assert np.allclose(centres, [[a, a], [b, a]]) and np.allclose(seconds, [1.0, 0.5]) and not outside.any()


def test_the_time_without_a_frontier_is_summed_awake_and_asleep_with_when_it_ran_out():
    a, b, none = 0.05, 0.15, (np.nan, np.nan, np.nan)
    goals = [(0.0, 1, a, a, 0.0), (0.5, 1, *none), (1.0, 0, *none), (1.5, 0, b, a, 0.0), (2.0, 0, *none),
             (2.5, 1, *none)]
    assert map_diag.without_frontier(goals) == (1.0, 1.0, 2.0)
    assert map_diag.without_frontier(goals[:4]) == (0.5, 0.5, None)
    assert map_diag.without_frontier([(0.0, 0, *none), (0.5, 1, *none)]) == (0.5, 0.5, 0.0)


def test_what_lies_past_the_outline_is_counted_in_the_outer_wall_near_it_and_beyond():
    # The outline's posts reach 2 * OUTLINE_POST (0.16 m) past it; a point inside counts in no band.
    in_wall, near, beyond = map_diag.past_bands([-0.1, 0.1, 0.16, 0.3, 0.5, 0.7], [1, 2, 4, 8, 16, 32])
    assert (in_wall, near, beyond) == (6, 24, 32)
    assert map_diag.past_bands([0.1, 0.7]) == (1, 0, 1)


def test_a_blind_cell_is_put_down_to_the_reading_of_the_ray_nearest_its_bearing():
    # The robot at the origin facing along x; the cell about 1 m ahead of the camera's eye, on the middle ray.
    cell = fast_reflex.cell(forage2d.CAMERA_X + 1.0, 0.0)[0]
    middle = forage2d.WALL_RAYS // 2

    def why(reading):
        walls = np.full(forage2d.WALL_RAYS, forage2d.WALL_REACH)
        walls[middle] = reading
        return blind_why.kind(cell, (0.0, (0.0, 0.0, 0.0), walls))[0]

    assert why(forage2d.WALL_NEAR[middle]) == "bound (near limit)"
    assert why(forage2d.WALL_REACH) == "none read"
    assert why(1.5) == "wall read: margin band before it"
    assert why(0.8) == "wall read: past it"
