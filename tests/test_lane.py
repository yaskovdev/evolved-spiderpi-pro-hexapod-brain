import numpy as np
import pytest

from robot import clutter_trial, family_report, lane_fit, lane_trial as trial, opposite_trial, rank_trial


def test_the_same_second_post_moves_across_the_path_in_both_rooms():
    keys = list(trial.keys())
    for variant in ("side", "cross"):
        _, name, seed = next(k for k in keys if k[1].endswith("-" + variant))
        positions = []
        for marker, source in (("", clutter_trial), ("other-", opposite_trial)):
            layout = name.replace("lane-", "lane-" + marker)
            start, posts, mask, ghost = source.draw(seed, layout.replace("lane-", ""))
            world, sites, hidden, decoy = trial.draw(seed, layout)
            assert start == world and ghost == decoy
            assert posts[:1] + posts[2:] == sites[:1] + sites[2:]
            np.testing.assert_array_equal(hidden, mask)
            x, y = sites[0]
            u, v = sites[1]
            assert y * v < 0. and .56 <= abs(y - v) <= .90 and abs(x - u) <= .20 * start["dx"]
            assert clutter_trial.noisy(layout) == (variant == "cross")
            positions.append(sites[1])
        assert positions[0] == positions[1]


def test_one_bad_placement_disqualifies_both_geometries_and_both_flanks():
    for seed, invalid in ((3600123, "ahead-lane-other-cross"), (3600170, "ahead-other-side")):
        _, _, _, _, gaps, include = trial.quartet(seed)
        assert not include
        assert [k for k, (a, b, c) in gaps.items() if a < .38 or b < .28 or c < .14] == [invalid]
        with pytest.raises(ValueError, match="not an eligible"):
            trial.draw(seed, "ahead-lane-" + invalid.split("-")[-1])
    for seed in (rank_trial.TRAIN + 32, rank_trial.TEST):
        with pytest.raises(ValueError):
            trial.quartet(seed)


def test_a_draw_with_cross_never_also_contributes_side_or_a_single_flank():
    loose, lane = list(trial.keys(False)), list(trial.keys())
    assert loose == [(c, k.replace("-lane-", "-"), s) for c, k, s in lane]
    seen = set()
    for first, other in zip(loose[::2], loose[1::2], strict=True):
        c, k, seed = first
        assert seed not in seen and k.endswith("-" + clutter_trial.variant(seed, "cross"))
        assert other == (c, k.replace("-", "-other-"), seed)
        seen.add(seed)


def test_a_different_goal_keeps_own_labels_even_with_two_departures(monkeypatch):
    keys = list(trial.keys())[:4]
    prefix = np.zeros((6, 4)), np.zeros((1, 13)), np.zeros((25, 3))
    scans = dict.fromkeys(keys, prefix)
    own = np.ones((4, 2, 4), dtype=int)
    own[1::2, 0, 2] = 0
    monkeypatch.setattr(lane_fit.family_fit, "departures",
                        lambda *_: (keys, [1, 1, 1, 2], np.zeros((4, 2, 48)), own))
    _, targets, rows = lane_fit.examples(scans, scans, "lane")
    assert [r["paired"] for r in rows] == [1, 1, 0, 0]
    np.testing.assert_array_equal(targets["lane"][:, 0, 2], [1, 0, 1, 0])
    np.testing.assert_array_equal(targets["lanepair"][:, 0, 2], [0, 0, 1, 0])


def test_opposite_effects_on_two_flanks_cancel_within_one_resampled_draw():
    from robot import width_pair_report

    def change(a, b):
        group = dict(region=dict(seed=1), lane=dict(clean=a), lanepair=dict(clean=b),
                     loose=dict(clean=b), loosepair=dict(clean=a))
        return family_report.effects(group, ("clean",))

    left, right = change("0", "1"), change("1", "0")
    assert left["lane"]["clean"] == 1 and left["loose"]["clean"] == -1
    row, = width_pair_report.intervals({("both", "busy"): [left, right]}, seed=404,
                                       contrasts=[("lane", "loose")], metrics=("clean",))
    assert row["draws"] == 1 and row["low"] == row["high"] == 0.
