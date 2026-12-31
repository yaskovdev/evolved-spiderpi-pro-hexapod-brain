import numpy as np
import pytest
import torch

from robot import twin_fit as trial


def test_a_pair_needs_the_same_prefix_and_the_exact_overlay_not_just_the_same_seed():
    before = np.zeros((3, 4)), np.ones((2, 13)), np.zeros((10, 3))
    bursts = np.full((64, 7), 2.)
    bursts[0, 3] = .28
    after = tuple(a.copy() for a in before)
    assert not trial.matched(None, after, bursts)
    with pytest.raises(AssertionError):
        trial.matched(before, after, bursts)
    after[1][0, 7] = .28
    assert trial.matched(before, after, bursts)
    for field, col in ((0, 3), (1, 0), (1, 2), (1, 11), (2, 1)):
        changed = tuple(a.copy() for a in after)
        changed[field][0, col] += .0001
        assert not trial.matched(before, changed, bursts)


def test_distillation_ignores_a_different_spinhold_path_and_freezes_the_encoder_for_head_tuning():
    rng = np.random.default_rng(399)
    x = rng.normal(size=(6, 5, 3))
    y = rng.integers(2, size=(6, 5, 2))
    torch.manual_seed(33)
    weights = [p.detach().numpy().copy() for p in trial.network(3, 2).parameters()]
    teacher = x.copy()
    teacher[:, 0] += 1e3
    baseline = trial.fit(x, y, x, weights, 86, epochs=2, tune=0)
    changed = trial.fit(x, y, teacher, weights, 86, epochs=2, tune=2)
    for a, b in zip(baseline[:-2], changed[:-2], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(baseline[-2], weights[-2])
    assert not np.array_equal(changed[-2], baseline[-2])
    teacher[:, 1] -= 5.
    different = trial.fit(x, y, teacher, weights, 86, epochs=2, tune=0)
    assert not np.array_equal(different[0], baseline[0])
