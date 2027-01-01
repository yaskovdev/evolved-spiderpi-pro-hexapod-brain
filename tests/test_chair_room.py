import numpy as np
import pytest

from robot import chair_room


def test_replay_preserves_the_scoring_pcs_exact_start_and_moved_leg():
    start = chair_room.Furniture(4599000, "open")
    moved = chair_room.Furniture(4599001, "left")
    assert np.radians(start.start["heading"]) == .2668291477473106
    assert moved.legs[0, 1] == .06872565672767336


@pytest.mark.parametrize("layout,first", [("left", 0), ("right", 4)])
def test_moving_one_whole_chair_blocks_only_the_direct_route(layout, first):
    for seed in range(4599000, 4599004):
        old = chair_room.Furniture(seed, "open")
        new = chair_room.Furniture(seed, layout)
        assert old.start == new.start
        np.testing.assert_array_equal(old.boxes[0].corners(), new.boxes[0].corners())
        shift = new.legs - old.legs
        expected = np.zeros_like(shift)
        expected[first:first + 4, 1] = shift[first, 1]
        np.testing.assert_allclose(shift, expected, rtol=0., atol=1e-15)
        assert old.gaps()[0] > chair_room.RADIUS > new.gaps()[0]
        # Include the two diagonal segments and the leg radius, not just the gap at mid-course.
        p = new.paths()[1]
        samples = np.linspace(p[:-1], p[1:], 1001).reshape(-1, 2)
        gap = np.linalg.norm(samples[:, None] - new.legs, axis=2).min() - .025
        assert new.gaps()[1] == pytest.approx(min(gap, new.boxes[0].gap(samples)), abs=1e-6)


def test_exit_watch_stops_at_first_crossing_not_at_reentry_or_descent():
    q = np.array([[0., 0.], [.9, .1], [1., -1.6], [1., -1.]])
    args = None, None, [1.4, 0.], "open", 0
    chair_room.boundary(q[:3], "edge", *args)
    chair_room.boundary(q[:2], "rest", *args)
    with pytest.raises(ValueError, match="exit"):
        chair_room.boundary(q, "rest", *args)
    with pytest.raises(ValueError, match="exit"):
        chair_room.boundary(q[:2], "edge", *args)
