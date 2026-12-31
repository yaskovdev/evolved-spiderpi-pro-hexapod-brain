import numpy as np
import pytest

from robot import family_fit, family_report, regret_fit


def test_a_family_can_disagree_on_obstacles_but_not_motion_or_destination():
    prefix = np.zeros((6, 4)), np.zeros((1, 13)), np.zeros((500, 3))
    prefix[1][0, 2] = np.nan
    other = tuple(v.copy() for v in prefix)
    other[0][2, 3] = .4
    other[1][0, 10] = .7
    keys = [("both", layout, 10) for layout in ("scatter", "side", "cross", "noise")] + [("both", "side", 11)]
    histories = dict(zip(keys, (prefix, other, other, prefix, prefix), strict=True))
    assert family_fit.families(keys, histories, [1, 1, 2, 1, 1]) == [[0, 1, 3], [2], [4]]
    for field, col in ((0, 0), (0, 2), (1, 0), (1, 3), (1, 11), (2, 1)):
        changed = tuple(v.copy() for v in other)
        changed[field][0, col] += .001
        assert not family_fit.matched(prefix, changed)


def test_success_is_intersected_per_route_and_outcome_not_pooled_across_the_menu():
    y = np.array([[[1, 0], [1, 1]], [[1, 1], [0, 0]], [[0, 1], [1, 1]]])
    targets = family_fit.labels(y, [[0, 2], [1]])
    np.testing.assert_array_equal(targets["local"], y)
    for i in (0, 2):
        np.testing.assert_array_equal(targets["all"][i], [[0, 0], [1, 1]])
        np.testing.assert_array_equal(targets["mean"][i], [[.5, .5], [1, 1]])
    np.testing.assert_array_equal(targets["all"][1], y[1])
    with pytest.raises(ValueError, match="one family"):
        family_fit.labels(y, [[0, 1], [1, 2]])


def test_a_swap_of_which_room_succeeds_is_a_loss_in_the_worst_pair_not_a_tie():
    y = np.array([[[1, 0], [0, 1]], [[0, 0], [1, 1]], [[1, 1], [0, 1]]], dtype=np.uint8)
    targets = regret_fit.labels(y, [[0, 1], [2]])
    np.testing.assert_array_equal(targets["local"][:2, 1], [[-1, 1], [1, 1]])
    for name in ("mean", "floor"):
        np.testing.assert_array_equal(targets[name][:2, 1], [[0, 1], [0, 1]])
    np.testing.assert_array_equal(targets["paired"][:2, 1], [[-1, 1], [-1, 1]])
    for values in targets.values():
        assert not values[:, 0].any()
        np.testing.assert_array_equal(values[2, 1], [-1, 0])


def test_regret_training_ignores_a_shared_offset_but_not_a_change_in_the_default():
    import torch

    scores = torch.tensor([[[3., -4.], [2., -3.]]])
    targets = torch.tensor([[[0., 0.], [-1., 1.]]])
    assert regret_fit.loss(scores, targets) == 0
    scores[0, 0, 0] -= 1.
    assert regret_fit.loss(scores, targets) > 0


def test_keeping_the_adaptive_rule_differs_from_fixing_the_same_offset():
    x = np.tile([.24, .12], (2, 3, 1))
    batched = family_fit.mark_default(x)
    np.testing.assert_array_equal(batched[1], family_fit.mark_default(x[1]))
    np.testing.assert_array_equal(batched[..., :2], x)
    np.testing.assert_array_equal(batched[..., 2], [[1, 0, 0], [1, 0, 0]])


def test_four_clean_walks_need_not_be_one_fixed_solution_and_one_strike_spoils_the_draw():
    rows = [dict(arm="straight", seed=10, clean="1", hit="1", touch="0", any_load=1) for _ in range(4)]
    fixed = {"straight", "wide+60"}
    assert family_report.across_rooms(rows, fixed)["fixed_clean"]
    rows[0]["arm"] = "wide+60"
    result = family_report.across_rooms(rows, fixed)
    assert result["four_clean"] and not result["fixed_clean"]
    for row in rows:
        row["arm"] = "spinhold"
    assert not family_report.across_rooms(rows, fixed)["fixed_clean"]
    rows[3].update(touch="1", clean="0")
    result = family_report.across_rooms(rows, fixed)
    assert result["any_touch"] and result["four_hit"] and not result["four_clean"]


def test_online_sample_balances_all_eight_cells_without_reusing_a_draw():
    decisions = {(mode, side + "-" + sector, seed): {"all": "spinhold" if seed == 0 else "straight"}
                 for mode in ("view-mid-ordinary", "view-mid-both") for side in ("left", "right")
                 for sector in ("native", "block") for seed in range(9)}
    sample = list(family_report.repeat_keys(decisions))
    assert len({k[:2] for k in sample}) == 8
    assert {k[2] for k in sample} == set(range(1, 9))


def test_agreement_separates_retaining_the_default_from_picking_another_detour():
    ref = dict(arm="spinhold", layout="left-block", seed=1, bend="0.0", touch=0, hit=1, clean=1, any_load=1)
    turn = dict(ref, arm="wide-84", touch=1, clean=0)
    other = dict(ref, arm="taper+12")
    batch = [dict(spinhold=ref, visible=turn, hidden=other, average=turn, agree=result)
             for result in (ref, other, turn)]
    batch.append(dict.fromkeys(batch[0], dict(ref, bend="")))
    rows = list(family_report.responses({("both-block", "busy"): batch}, "busy"))
    assert [r["change"] for r in rows] == ["decline", "replace", "same", "no_departure"]
    assert [(r["disagree"], r["touch"], r["clean"]) for r in rows] == [
        (1, -1, 1), (1, -1, 1), (1, 0, 0), (0, 0, 0)]
