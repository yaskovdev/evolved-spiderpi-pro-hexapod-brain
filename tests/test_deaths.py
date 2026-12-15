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
