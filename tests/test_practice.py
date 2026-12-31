import numpy as np
import pytest

from robot import lane_trial, practice_trial as trial, rank_trial


@pytest.mark.parametrize("seed", [3600040, 3600104])
def test_only_first_lateral_coordinate_changes(seed):
    start, original, mask, ghost, _, _ = lane_trial.quartet(seed)
    offsets = []
    for layout in original:
        if "-lane-" in layout:
            continue
        values = []
        for name in ("shade", "near"):
            world, sites, hidden, decoy = trial.draw(seed, layout, name=name)
            assert world == start and decoy == ghost
            np.testing.assert_array_equal(hidden, mask)
            assert sites[0][0] == original[layout][0][0] and sites[1:] == original[layout][1:]
            values.append(sites[0][1])
        y, z = values
        assert abs(y) <= .05 and y * z > 0. and abs(z - y) == pytest.approx(.06)
        offsets.append(values)
    assert offsets[0] == offsets[1]


def test_one_bad_geometry_rejects_both_geometries_and_both_flanks():
    for seed, bad in ((3600049, "shade"), (3600251, "near")):
        _, _, _, _, gaps, _ = trial.placements(seed)
        assert {name for (name, _), (x, y, z) in gaps.items() if x < .38 or y < .28 or z < .14} == {bad}
        for name, layout in gaps:
            with pytest.raises(ValueError, match="ineligible"):
                trial.draw(seed, layout, name=name)
    with pytest.raises(ValueError):
        trial.draw(rank_trial.TEST, "ahead-side")


def test_missing_one_departure_removes_both_slots_and_never_borrows_a_neighbour():
    keys = list(lane_trial.keys(False))[:6]
    assert trial.complete(keys, {keys[i] for i in (0, 2, 3, 5)}) == keys[2:4]
    with pytest.raises(ValueError):
        trial.complete([keys[0], keys[3]], set(keys))
    with pytest.raises(ValueError):
        trial.complete(keys[:-1], set(keys))


def test_step_and_adjacent_examples_replace_only_the_same_complete_pairs():
    from robot.practice_fit import slots

    keys = list(lane_trial.keys(False))[:8]
    data = dict(shade=set(keys[:4]), step=set(keys) - {keys[1]}, near=set(keys) - {keys[3]})
    selected = dict(slots(keys, data))
    for k in keys[:4]:
        assert selected[k] == dict(repeat="old", shade="shade", near="shade", practice="shade")
    for k in keys[4:]:
        assert selected[k] == dict(repeat="old", shade="old", near="near", practice="step")


def test_training_lock_preserves_repeated_and_substituted_rows_even_with_identical_inputs():
    from robot.practice_fit import slots, training

    a, b, c, d = list(lane_trial.keys(False))[:4]
    data = {"old": {k: (0, i, 1) for i, k in enumerate((d, a, b, c))},
            "shade": {a: (0, 4, 1), b: (0, 5, 1)},
            "near": {d: (0, 6, 1), c: (0, 7, 1)},
            "step": {c: (0, 8, 0), d: (0, 9, 0)}}
    arrays = training(data, list(slots([a, b, c, d], data)))
    for name, tail in (("repeat", [1, 2, 3, 0]), ("shade", [4, 5, 3, 0]),
                       ("near", [4, 5, 7, 6]), ("practice", [4, 5, 8, 9])):
        np.testing.assert_array_equal(arrays["labels"][arrays[name]], [0, 1, 2, 3, *tail])


def test_step_subset_includes_failed_searches_and_shared_contacts_use_the_actual_search():
    from robot import practice_report

    def visit(step, bend, left, right):
        return {"choice": dict(reveal=step), "reveal": dict(bend=bend),
                "reveal-lanepair": dict(touch=left), "reveal-loosepair": dict(touch=right)}

    failed = visit("-1", "", "0", "0")
    rescued = visit("1", "0.0", "1", "1")
    other = visit("", "0.12", "1", "0")
    parts = dict(practice_report.subsets({("both", "centre"): [failed, rescued, other]}))
    assert parts["both", "centre-step"] == [failed, rescued]
    assert parts["both", "centre-no-step"] == [other]
    assert parts["both", "centre-shared"] == [rescued]
