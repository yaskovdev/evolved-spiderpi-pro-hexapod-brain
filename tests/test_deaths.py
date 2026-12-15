"""The deaths' sorting (spider/deaths.py)."""
import numpy as np

from spider import deaths


def test_the_way_goes_round_a_wall_and_is_none_through_a_closed_one():
    start, target = np.array([-1.0, 0.0]), np.array([[1.0, 0.0]])
    open_ = deaths.way_lengths(2.0, np.zeros((0, 2)), np.zeros(0), start, target, 0.15)
    assert abs(open_[0] - 1.9) < 0.06
    # Posts across the middle leave a 0.7 m gap at the top, room for the 0.56 m body.
    ys = np.arange(-2.0, 1.21, 0.1)
    posts = np.stack([np.zeros_like(ys), ys], axis=1)
    round_ = deaths.way_lengths(2.0, posts, np.full(len(ys), 0.1), start, target, 0.15)
    assert 3.0 < round_[0] < 4.5
    ys = np.arange(-2.0, 2.01, 0.1)
    posts = np.stack([np.zeros_like(ys), ys], axis=1)
    assert np.isinf(deaths.way_lengths(2.0, posts, np.full(len(ys), 0.1), start, target, 0.15)[0])


def test_aim_takes_the_nearest_plate_held_lit_and_counts_the_mapped_walls_its_own_way_crosses():
    from spider import fast_reflex
    # Its map is sure of a wall at x = 0.5 from side to side, between where it died (-1, 0) and plate 0.
    grid = np.zeros(fast_reflex.GRID * fast_reflex.GRID)
    for y in np.arange(-fast_reflex.EXTENT + 0.05, fast_reflex.EXTENT, fast_reflex.CELL):
        grid[fast_reflex.cell(0.5, y)[0]] = fast_reflex.LIMIT
    docks = np.array([[1.0, 0.0], [-1.0, 0.8], [-2.0, -2.0], [2.0, 2.0]])
    food = np.zeros((fast_reflex.TAG_LIMIT, 3))
    food[:, :2] = docks
    # Plate 1, the nearest, is held dark till 50 s; plate 3 is unknown.
    snap = {"time": 10.0, "pos": np.array([-1.0, 0.0]), "grid": grid, "food": food,
            "known": np.array([True, True, True, False]), "until": np.array([0.0, 50.0, 0.0, 0.0]),
            "flags": np.array([0, 0, 0, 0, 0, 0, 200, 4, 1, 2, 3])}
    row = deaths.aim(snap, docks, 0.15, 2.5, np.zeros((0, 2)), np.zeros(0), np.array([True, True, False, False]),
                     np.array([-1.0, 0.0]))
    assert row["goal"] == "0" and row["goal_lit"] == "yes"
    assert abs(row["goal_straight"] - 2.0) < 1e-9
    assert row["crossed"] > 0
    assert row["best"] == "1" and row["best_way"] < 0.8
