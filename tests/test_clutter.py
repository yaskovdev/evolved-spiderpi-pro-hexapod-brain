from collections import Counter

import numpy as np
import pytest

from robot import clutter_fit, clutter_gate, clutter_report, clutter_trial as trial, flank_trial, rank_trial
from spider import forage2d


def test_factorial_fits_keep_the_same_starts_and_balance_the_original_difficulties():
    original = list(rank_trial.keys("train"))
    assert list(trial.keys("rank")) == original
    extra = set()
    for arm in ("side", "noise", "cross"):
        strata = Counter()
        for k, old in zip(trial.keys(arm), original, strict=True):
            mode, layout, seed = k
            assert (mode, seed) == (old[0], old[2])
            facing, change = layout.split("-")
            assert old[1] == facing + "-scatter"
            strata[mode, facing, rank_trial.design(seed)[2], change] += 1
            if k != old:
                extra.add(k)
        assert set(strata.values()) == ({16} if arm == "cross" else {32})
    assert sorted(trial.keys()) == sorted(extra)
    for seed in (rank_trial.TEST, rank_trial.PILOT, 3900000):
        with pytest.raises(ValueError):
            trial.draw(seed, "ahead-side")


def test_fake_reports_do_not_add_a_post_and_physical_changes_share_their_masks():
    for seed in range(rank_trial.TRAIN + 96, rank_trial.TRAIN + 100):
        base = trial.draw(seed, "ahead-scatter")
        side = trial.draw(seed, "ahead-side")
        assert len(side[1]) > len(base[1]) and side[1][:len(base[1])] == base[1]
        np.testing.assert_array_equal(side[2][:len(base[2])], base[2])
        for change, expected in (("noise", base), ("cross", side)):
            room = trial.scene(("view-mid-both", "ahead-" + change, seed))
            np.testing.assert_array_equal(room.centres[0, :-1], expected[1])
            np.testing.assert_array_equal(room.missed_posts[0], expected[2])
            np.testing.assert_array_equal(room.initial_disc, [base[0]["dx"], 0.])
            assert room.ghost[0] == base[3]


def test_a_lost_departure_cannot_borrow_the_original_menu_or_history():
    groups = {k: {"spinhold": k} for k in (*trial.keys("rank"), *trial.keys())}
    histories = {k: k for k in groups}
    seed = rank_trial.TRAIN + 96
    removed = histories.pop(("view-mid-ordinary", "ahead-cross", seed))
    selected, histories = clutter_fit.select("cross", groups, histories)
    assert selected[removed]["spinhold"] == removed
    assert all(k[-1] != seed for k in histories)
    assert all(selected[k]["spinhold"] == history for k, history in histories.items())
    assert {k[1].split("-")[1] for k in histories} == {"scatter", "side", "noise", "cross"}


def test_spurious_sectors_are_shared_for_both_rooms_and_cannot_erase_a_nearer_obstacle():
    seed = rank_trial.TRAIN + 96
    first = trial.interference(seed)
    assert not first.flags.writeable
    valid = first < forage2d.WALL_REACH
    np.testing.assert_array_equal(valid[0], valid[1])
    assert np.all(valid.any(axis=1)) and np.all(first[valid] >= .18) and np.all(first[valid] <= 1.64)
    for change in ("noise", "cross"):
        key = "view-mid-ordinary", "ahead-" + change, seed
        room = trial.scene(key)
        original = rank_trial.scene(key, sample=trial.draw)
        room.camera_delay = original.camera_delay = 0
        q = np.zeros(27)
        q[3] = 1.
        for t in range(2):
            native = original.capture(t, [q])
            delivered = room.capture(t, [q])
            np.testing.assert_array_equal(delivered[0], np.minimum(native[0], first[t]))
            for a, b in zip(delivered[1:], native[1:], strict=True):
                np.testing.assert_array_equal(a, b)


def test_fresh_gates_change_only_the_extra_posts_not_the_goal_or_original_masks():
    seeds = Counter(k[-1] for k in clutter_gate.keys())
    old = {k[-1] for k in (*flank_trial.keys(), *clutter_gate.keys(True), *rank_trial.keys("test"))}
    assert old.isdisjoint(seeds)
    for seed in seeds:
        with pytest.raises(ValueError):
            trial.variant(seed, "cross")
        start, gate, mask, ghost = clutter_gate.draw(seed, "open-native")
        left, right = [clutter_gate.draw(seed, s) for s in ("left-native", "right-block")]
        for world, posts, hidden, error in (left, right):
            assert world == start and posts[:2] == gate and ghost == error
            np.testing.assert_array_equal(hidden[:2], mask)
        np.testing.assert_array_equal(left[2], right[2])
        np.testing.assert_array_equal(np.array(left[1][2:]) * [1, -1], right[1][2:])


def test_holdout_compares_each_online_choice_and_preserves_a_failed_departure():
    first, stop = list(clutter_gate.keys(True))[:2]
    arms = dict(rank="wide+84", side="wide-84", noise="spinhold", cross="straight")
    ref = dict(bend="0.0", goal="1", **arms)
    group = dict(spinhold=ref, **{a: {"arm": a} for a in arms.values() if a != "spinhold"})
    missing = dict(bend="", **dict.fromkeys(arms, ""))
    groups = {first: group, stop: dict(spinhold=missing)}
    plan = dict(bend=0., goal=1, **arms)
    with pytest.raises(ValueError, match="different online"):
        clutter_report.assign(groups, {first: dict(plan, cross="spinhold")}, True)
    clutter_report.assign(groups, {first: plan}, True)
    for m, route in arms.items():
        assert clutter_gate.selected(group, m) is group[route] is group[m]
        assert clutter_gate.selected(groups[stop], m) is missing
