import numpy as np
import pytest

from robot import rank_routes, scenario_choices as choices


def test_worst_paired_gain_is_not_the_difference_between_worst_absolute_scores():
    # The left rooms are harder, but only the right ones lose clean hits with route 1.
    scores = np.zeros((2, 4, len(rank_routes.MENU), 4))
    scores[1, :3, 0] = 1.
    scores[0, :, 1] = scores[1, :2, 1] = 1.
    scores[0, 0, 2] = scores[1, :, 2] = 1.
    assert rank_routes.select(scores.mean(axis=(0, 1))) == rank_routes.MENU[1]
    assert rank_routes.select(scores.mean(axis=1).min(axis=0)) == rank_routes.MENU[1]
    gains = scores - scores[:, :, :1]
    assert rank_routes.select(choices.robust(gains)) == rank_routes.MENU[2]
    gains[0, 0, 2, 3] = -1.
    assert rank_routes.select(choices.robust(gains)) == "spinhold"


def test_nearest_line_side_is_not_always_the_first_post_and_never_uses_a_test_room(monkeypatch):
    def draw(seed, layout):
        return None, [(0.5, .18), (0.8, -.12 if seed % 2 else -.18)], None, None

    monkeypatch.setattr(choices.rank_trial, "draw", draw)
    first = choices.rank_trial.TRAIN
    np.testing.assert_array_equal(choices.training_sides([first, first + 1]), [True, False])
    with pytest.raises(ValueError, match="non-training"):
        choices.training_sides([choices.rank_trial.TEST])


def test_identical_sweeps_select_the_same_rooms_despite_storage_order_and_missing_a_side_nearby():
    x = np.zeros((6, len(rank_routes.MENU), rank_routes.PLAN + 1))
    x[:, 0, -1] = [1, 1, 3, 5, 7, 9]
    y = np.zeros((6, len(rank_routes.MENU), 4))
    y[0, 1] = y[1, 2] = y[3, 1] = 1
    y[4, 1] = y[5, 1] = 1
    seeds = np.arange(6)
    scale = np.ones(x.shape[-1])
    scale[-1] = 2.
    for ix in (seeds, seeds[::-1]):
        bank = choices.Library(x[ix], y[ix], seeds[ix], seeds[ix] < 3, scale, k=1)
        scores, radii = bank.lookup(np.zeros_like(x[0]))
        np.testing.assert_array_equal(radii, [.5, 2.5])
        assert rank_routes.select(scores["sides"]) == rank_routes.MENU[1]
        np.testing.assert_array_equal(scores["near"][1:3], .5)
        np.testing.assert_array_equal(scores["pool"][1], 1.)
        changed = x[-1].copy()
        changed[0, -1] = 3.
        other, _ = bank.lookup(changed)
        np.testing.assert_array_equal(other["blind"], scores["blind"])
        assert rank_routes.select(other["sides"]) == "spinhold"
        assert rank_routes.select(other["pool"]) == rank_routes.MENU[1]
        expected = [[0, 0, 1, 1, 2, 3], [2, 2, 1, 1, 1, 1]]
        np.testing.assert_allclose(bank.limits(), np.percentile(expected, 95, axis=1))
