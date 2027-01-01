from types import SimpleNamespace

import numpy as np
import pytest

from robot import matched_detours as model, matched_detours_lock as lock


def test_use_the_last_delivered_ranges_but_not_the_departure_command():
    reports = np.zeros((31, 4))
    views = np.zeros((6, 13))
    actions = np.zeros((150, 3))
    reports[:, 2] = np.arange(31)
    reports[-3:, 3] = [4., 0., .9]
    views[:, 0] = np.arange(25, 151, 25)
    views[:-1, 11:] = np.nan
    views[-1, 8:] = [0., 1.8, 2., .35, -.7]
    clock = (-1, "25", "150")
    motion, echo, camera = model.features(clock, (reports, views, actions))
    np.testing.assert_array_equal(motion, np.r_[-1., 25., 150., .35, -.7, np.arange(-24, 1)])
    np.testing.assert_array_equal(echo.reshape(2, -1)[:, -3:], [[4., 0., .9], [0., 0., 1.]])
    np.testing.assert_array_equal(camera.reshape(2, -1)[:, -3:], [[0., 1.8, 2.], [0., 1., 0.]])
    actions[:] = 17
    reports[:6] = 10
    views[0] = 20
    for block, ref in zip(model.features(clock, (reports, views, actions)), (motion, echo, camera), strict=True):
        np.testing.assert_array_equal(block, ref)
    with pytest.raises(ValueError, match="departure"):
        model.features(clock, (reports, views, np.zeros((151, 3))))


def test_rotate_only_matched_centre_rows_within_flank_and_stream():
    keys = [(room, layout, seed) for layout in ("right-native", "left-native", "right-block")
            for seed in (9, 2, 7, 1) for room in ("centre", "gate") if seed != 2 or room == "centre"]
    good, bad = model.matches(keys), model.matches(keys, broken=True)
    assert good.shape == (9, 2)
    np.testing.assert_array_equal(np.sort(good, axis=0), np.sort(bad, axis=0))
    for (i, j), (a, b) in zip(good, bad, strict=True):
        _, layout, seed = keys[i]
        assert a == i and keys[j] == ("centre", layout, seed)
        assert keys[b] == ("centre", layout, {1: 7, 7: 9, 9: 1}[seed])


@pytest.mark.parametrize("pairs", [[], [(1, 3), (4, 0)]])
def test_kernel_solve_matches_primal_ridge_with_observed_differences(pairs):
    rng = np.random.default_rng(433)
    x, z, y = rng.normal(size=(5, 3)), rng.normal(size=(7, 3)), rng.normal(size=(5, 4))
    effect = np.array(pairs, dtype=int).reshape(-1, 2)
    i, j = effect.T
    design = np.vstack((x, x[i] - x[j]))
    labels = np.vstack((y, y[i] - y[j]))
    penalty = 1 + 2 * len(pairs) / len(x)
    expected = z @ np.linalg.solve(design.T @ design + penalty * np.eye(3), design.T @ labels)
    scores = model.predict(x @ x.T, z @ x.T, y, effect, audit=True)
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    with pytest.raises(ValueError, match="disjoint"):
        model.predict(x @ x.T, z @ x.T, y, np.array([[1, 3], [3, 4]]))


def test_require_both_flanks_of_same_room_even_if_one_did_not_leave():
    left, right = ("gate", "left-block", 1), ("gate", "right-block", 1)
    walks = {left: SimpleNamespace(clean={"straight", "hold-24"}),
             right: SimpleNamespace(clean={"hold-24", "taper+36"})}
    assert lock.target(left, walks) == lock.target(right, walks) == [a == "hold-24" for a in lock.ROUTES]
    walks[left].clean.clear()
    assert not any(lock.target(right, walks))


def test_held_outcomes_and_other_held_observations_cannot_change_a_fit():
    walks, observed = {}, {}
    rng = np.random.default_rng(8)
    for room in ("gate", "centre"):
        for side in ("left", "right"):
            for seed in range(4):
                key = room, f"{side}-block", seed
                walks[key] = SimpleNamespace(clean={lock.ROUTES[seed % 2]})
                observed[key] = tuple(rng.normal(size=3) for _ in range(3))
    before, n, pairs = lock.split(observed, walks, [0, 1, 2], [3])
    assert n == 12 and pairs == 6 and len(before) == 4
    for key in before:
        walks[key].clean.clear()
    changed = "gate", "left-block", 3
    observed[changed] = tuple(np.full(3, 1e6) for _ in range(3))
    after, _, _ = lock.split(observed, walks, [0, 1, 2], [3])
    for key in before.keys() - {changed}:
        np.testing.assert_array_equal(before[key], after[key])
    with pytest.raises(ValueError, match="whole-draw"):
        lock.split(observed, walks, [0, 1, 2], [2, 3])


def test_round_before_breaking_ties_by_request_order():
    np.testing.assert_array_equal(model.winner(np.array([[.1, .1 + 2e-13], [.1, .1 + 9e-13]])), [0, 1])


def test_carry_only_the_offset_not_the_search_or_the_other_walk():
    from robot import matched_detours_report as report

    gate = "gate", "left-block", 1
    centre = "centre", "left-block", 1
    starts, fixed, scores, walks = {}, {}, {}, {}
    for key, schedule, choice in ((gate, "turn", "straight"), (centre, "right0", "hold-36")):
        ref = dict(schedule=schedule, departure="600", tick="", inputs=key[0], goal="0")
        menu = {a: dict(ref, digest=schedule + a, **dict.fromkeys(report.METRICS, int(a == choice)))
                for a in ("straight", "hold-36")}
        starts[key] = dict(retry=ref, menus={schedule: menu})
        fixed[key] = dict.fromkeys(model.METHODS, choice)
        scores[key] = np.zeros((len(model.METHODS), len(lock.ROUTES)))
        walks[key] = SimpleNamespace(clean={choice})
        walks[key[0], "right-block", 1] = SimpleNamespace(clean={choice})
    rows, errors = report.comparisons(starts, fixed, scores, walks)
    there, back = rows[:2]
    assert (there["digest"], there["other_digest"]) == ("turnstraight", "turnhold-36")
    assert (back["digest"], back["other_digest"]) == ("right0hold-36", "right0straight")
    assert errors[0]["mse"] == pytest.approx(2 / len(lock.ROUTES))
    with pytest.raises(ValueError, match="missing approach"):
        report.execute(starts[gate], "")
    refused = dict(retry=dict(departure="", touch="1"))
    assert report.execute(refused, "") is refused["retry"]
    with pytest.raises(ValueError, match="unavailable"):
        report.execute(refused, "straight")
