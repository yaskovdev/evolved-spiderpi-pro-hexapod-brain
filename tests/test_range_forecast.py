import numpy as np
import pytest

from robot import range_forecast as trial
from spider import forage2d


def test_crossing_exposures_preserves_marginals_but_not_runs_of_the_same_warning():
    x = np.repeat([.6, 1.6], 14).reshape(2, 2, 7)
    y = x[0].copy()
    held = trial.joint(x, y)
    assert held["energy"] == pytest.approx(np.sqrt(14) / 4)
    assert held["temporal"] == held["spatial"] == 0.
    assert held["repeat"] == .25 and held["cross_repeat"] == .75 ** 2
    x[:, 1] = x[::-1, 1]
    switched = trial.joint(x, y)
    assert switched["temporal"] == switched["repeat"] == 1.
    assert switched["cross_time"] == held["cross_time"] == .25
    assert switched["cross_repeat"] == held["cross_repeat"]
    assert trial.independent([0., 0., 1.], [1., 1.]) == pytest.approx(2 / 3)


def test_only_adjacent_fixes_count_and_spatial_differences_never_cross_a_frame_boundary():
    real = np.ones((5, 7))
    real[1, 0] = 2.
    q = np.zeros((5, 3))
    q[2] = np.nan
    rows = list(trial.transitions("a2", "test", q, real, {"tape": np.ones((1, 5, 7))}))
    assert [r["decision"] for r in rows] == [2, 5]
    assert rows[0]["spatial"] == 1 / 12 and rows[1]["energy"] == 0.
    assert rows[0]["temporal"] == 1 / 7


def test_donor_selection_leaves_out_both_walks_and_keeps_the_prefix_of_whole_blocks():
    bank = {name: np.arange(28).reshape(4, 7) + 100 * i for i, name in enumerate(("b1", "a2", "a1"))}
    tape, sources = trial.donor_tape(bank, "b1", [372], 6)
    assert {r["donor"] for r in sources} == {"a2"}
    np.testing.assert_array_equal(tape[0], np.vstack((bank["a2"], bank["a2"][:2])))
    del bank["a1"]
    with pytest.raises(ValueError, match="partner"):
        trial.donor_tape(bank, "b1", [372], 6)


def test_noise_is_bounded_per_sector_without_altering_native_or_donor_ranges():
    native = np.full((2, 3, 7), 1.2)
    tape = np.full_like(native, 2.)
    tape[0, 0, 2] = .72
    extra = np.full_like(native, .52)
    draws = trial.forecasts(native, extra, tape)
    np.testing.assert_array_equal(draws["bounded"][0, 0], np.maximum(.52, forage2d.WALL_NEAR))
    assert (draws["noise"] == .52).all() and (native == 1.2).all()
    assert draws["block"][0, 0, 2] == .72 and draws["block"][0, 0, 0] == 1.2
