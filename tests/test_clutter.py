from collections import Counter

import numpy as np
import pytest

from robot import clutter_fit, clutter_trial as trial, rank_trial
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
