import numpy as np
import pytest

from robot import clutter_trial, opposite_fit, opposite_trial as trial, rank_trial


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


def test_compare_requires_three_departures_with_the_same_goal_and_motion_not_the_same_echo():
    keys = next(trial.triples())
    index = {k: i for i, k in enumerate(keys)}
    histories = {k: (np.zeros((6, 4)), np.zeros((1, 13)), np.zeros((25, 3))) for k in keys}
    y = np.zeros((3, 2, 4), dtype=int)
    y[1:, 0, 2] = 1
    y[2, 1, 2] = 1
    x = np.zeros((3, 2, 49))

    def result(goals=(1, 1, 1)):
        return opposite_fit.compare(keys, index, histories, goals, x, y)

    assert result()["same_history"] and result()["same_inputs"]
    assert result()["different_clean"] and result()["shared_clean"] == 1
    histories[keys[1]][0][0, 3] = .27
    histories[keys[2]][1][0, 6] = .9
    x[1, 0, 2] = .27
    assert result()["complete"] and not result()["same_history"] and not result()["same_inputs"]
    assert not result((2, 1, 1))["complete"]
    histories[keys[2]][2][3, 1] = .1
    assert not result()["complete"]
    histories[keys[2]][2][3, 1] = 0.
    index.pop(keys[0])
    assert not result()["complete"]


def test_only_occupied_rows_of_a_complete_triple_change_and_bare_is_not_a_third_vote():
    y = np.array([[[0, 1], [1, 1]], [[1, 0], [1, 1]], [[1, 1], [0, 1]], [[1, 0], [0, 0]]])
    targets = opposite_fit.labels(y, [(0, 1, 2)])
    for values in targets.values():
        np.testing.assert_array_equal(values[[0, 3]], y[[0, 3]])
    np.testing.assert_array_equal(targets["own"], y)
    np.testing.assert_array_equal(targets["bare"][1:], [[[0, 0], [1, 1]], [[0, 1], [0, 1]], y[3]])
    for i in (1, 2):
        np.testing.assert_array_equal(targets["half"][i], [[1, .5], [.5, 1]])
        np.testing.assert_array_equal(targets["swap"][i], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="distinct"):
        opposite_fit.labels(y, [(0, 1, 2), (3, 2, 1)])
