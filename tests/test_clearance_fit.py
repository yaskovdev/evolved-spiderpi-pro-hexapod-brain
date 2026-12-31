from types import SimpleNamespace

import numpy as np
import pytest

from robot import clearance_fit as fit, clearance_labels, clearance_scores, rank_routes


def test_training_labels_measure_the_default_and_fixed_lines_in_the_departure_frame():
    scan = SimpleNamespace(original=.36, axis=[np.pi / 2], distance=[1.2])
    q = np.array([1., 2., .1, np.sqrt(.5), 0., 0., np.sqrt(.5)])
    gaps = clearance_labels.gaps(scan, np.pi / 2, q, [[1. - .18, 2. + .9]])
    np.testing.assert_allclose(gaps[0], -.305)
    assert gaps[0] == gaps[rank_routes.MENU.index("taper+36")]
    assert gaps[0] < gaps[rank_routes.MENU.index("hold+36")]
    np.testing.assert_allclose(gaps[rank_routes.MENU.index("straight")], .18 - .305)


def test_zero_is_not_positive_and_shuffling_preserves_the_whole_menu_and_outcome():
    gaps = np.array([[-.10, -.05, 0., .05, .10, .11], [.22, .2, -.2, 0., .01, -.04], [.1] * 6])
    y = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 1]])
    outcomes = np.broadcast_to(y, (*gaps.shape, 4)).copy()
    labels = fit.labels(outcomes, gaps)
    np.testing.assert_array_equal(labels["bands"][0] // 6, np.arange(6))
    assert sorted(map(tuple, labels["bands"] // 6)) == sorted(map(tuple, labels["shuffle"] // 6))
    for name, indices in labels.items():
        scores, prob = fit.marginals(np.eye(6 if name == "outcome" else 36)[indices])
        np.testing.assert_array_equal(scores, outcomes)
        if name == "bands":
            np.testing.assert_array_equal(prob, gaps > 0.)
    outcomes[0, 5, 2] = 1
    with pytest.raises(ValueError):
        fit.labels(outcomes, gaps)


def test_score_sums_across_bands_without_a_hard_clearance_gate():
    p = np.zeros((len(rank_routes.MENU), 36))
    p[:, 0] = .3
    p[:, 5] = .7
    p[1] = 0.
    p[1, [2, 8, 14, 10]] = [.2, .3, .2, .3]
    scores, positive = fit.marginals(p)
    np.testing.assert_allclose(scores[1], [.7, .7, .7, 1.])
    assert not positive.any() and rank_routes.select(scores) == "straight"


def test_ranking_omits_clear_misses_and_walls_but_brier_keeps_both_and_omits_default():
    paths = [dict(clean=1, touch=0, obstacle=""), dict(clean=0, touch=1, obstacle="leg0"),
             dict(clean=0, touch=0, obstacle=""), dict(clean=0, touch=1, obstacle="y1")]
    scores = np.zeros((3, 5, 4))
    scores[:, :, 0] = [1., 1., 0., 0., 1.]
    scores[:, :, 2] = [1., 1., 0., 0., 1.]
    signs = np.array([1., 0., -1., 1.])
    positive = np.tile([1., 1., 0., 0., 1.], (2, 1))
    result = clearance_scores.measure({}, paths, scores, positive, -signs, signs)
    assert result["pairs"] == 1 and result["rank_bands"] == 1.
    assert result["contact_bands"] == .5 and result["clean_bands"] == .25
    assert result["gap_bands"] == 0. and result["gap_line"] == .75
    paths[1]["obstacle"] = "x1"
    result = clearance_scores.measure({}, paths, scores, None, None, None)
    assert result["rank_bands"] is None and result["contact_bands"] == .5
