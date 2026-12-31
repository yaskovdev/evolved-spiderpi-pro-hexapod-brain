import numpy as np
import pytest

from robot import clutter_trial, opposite_trial as trial, rank_trial


def test_only_the_added_posts_move_and_the_sector_tape_stays_with_the_draw():
    seed = rank_trial.TRAIN + 96
    original = rank_trial.draw(seed, "ahead-scatter")
    n = len(original[1])
    for name in ("side", "cross"):
        start, posts, mask, ghost = clutter_trial.draw(seed, "ahead-" + name)
        key = "view-mid-ordinary", "ahead-other-" + name, seed
        world, sites, hidden, error = trial.draw(seed, key[1])
        assert world == start and error == ghost and sites[:n] == original[1]
        np.testing.assert_array_equal(hidden, mask)
        np.testing.assert_array_equal(sites[n:], np.asarray(posts[n:]) * [1, -1])
        delivered = clutter_trial.scene(key, sample=trial.draw)
        native = rank_trial.scene(key, sample=trial.draw)
        np.testing.assert_array_equal(delivered.centres[0, :-1], sites)
        q = np.zeros(27)
        q[3] = 1.
        raw = native.capture(0, [q])[0]
        target = np.minimum(raw, clutter_trial.interference(seed)[0]) if name == "cross" else raw
        np.testing.assert_array_equal(delivered.capture(0, [q])[0], target)


def test_an_overlapping_reflection_is_excluded_not_redrawn_or_substituted():
    seed = rank_trial.TRAIN + 233
    layout = "ahead-other-cross"
    with pytest.raises(ValueError, match="too close"):
        trial.draw(seed, layout)
    with pytest.raises(ValueError):
        trial.draw(rank_trial.TEST, layout)
    row, = [r for r in trial.manifest() if r["seed"] == seed and r["layout"] == layout]
    assert not row["include"] and row["min_gap"] < .14
    assert (row["condition"], layout, seed) not in set(trial.keys())
