"""Where the frontier the brain went for lay (spider/map_diag.py)."""
import math

import numpy as np

from spider import fast_reflex, map_diag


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
