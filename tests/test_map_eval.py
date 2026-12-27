"""The memory map measured against the truth (spider/map_eval.py)."""
import math

import numpy as np

from spider import map_eval

EXTENT, CELL = 3.0, 0.1


def room():
    """A 4 m square room of posts (r 0.08, every 0.05 m) on a 6 m map, its truth (start at the origin) and a map
    that holds it exactly: the surface cells walls, the floor clear of them free."""
    side = np.arange(-2.0, 2.0001, 0.05)
    edge = np.full_like(side, 2.0)
    centres = np.concatenate([np.stack(p, 1) for p in ((side, edge), (side, -edge), (edge, side), (-edge, side))])
    truth = map_eval.truth_grid(centres, np.full(len(centres), 0.08), (0.0, 0.0), 60, EXTENT, CELL)
    grid = np.where(truth["surface"], 4.0, np.where(truth["floor"] & ~truth["surface"], -1.0, 0.0))
    return truth, grid


def measure(truth, grid, **kw):
    return map_eval.map_metrics(grid, truth, ((0.0, 0.0), 0.0), ((0.0, 0.0), 0.0), extent=EXTENT, cell=CELL, **kw)


def test_a_true_map_is_precise_and_complete():
    truth, grid = room()
    m = measure(truth, grid)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["stray"] == 0
    assert m["false_free"] == 0 and m["floor_known"] == 1.0
    assert abs(m["explored"] - (grid != 0).sum() * CELL ** 2) < 1e-9


def test_a_shifted_map_loses_precision_and_opens_the_wall_unless_framed():
    truth, grid = room()
    shifted = np.roll(grid, 3, axis=0)
    m = measure(truth, shifted)
    assert m["precision"] < 0.75 and m["recall"] < 0.75 and m["false_free"] > 0
    framed = measure(truth, shifted, frame=(-0.3, 0.0, 0.0))
    assert framed["precision"] == 1.0 and framed["false_free"] == 0


def test_a_mat_off_by_0_3_m():
    truth, grid = room()
    m = measure(truth, grid, mats=[(1.0, 0.3), (-1.2, 1.2)], plates=[(1.0, 0.0), (0.5, -1.0)])
    assert math.isclose(m["mat_error"], (0.3 + math.hypot(2.2, 1.2)) / 2)
    assert m["false_mats"] == 1 and m["missed_mats"] == 1 and m["plates_seen"] == 2
