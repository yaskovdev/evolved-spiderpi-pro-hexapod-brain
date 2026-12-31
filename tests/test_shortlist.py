from itertools import permutations

import numpy as np

from robot import rank_routes, shortlist, shortlist_report as report


def test_only_the_score_checks_change_and_fixed_ranks_do_not_depend_on_the_default():
    scores = np.zeros((len(rank_routes.MENU), 4))
    scores[1:4] = [[0., 0., 3., -1.], [1., 0., 2., 0.], [1., 1., 2., 1.]]
    ranks, passed = shortlist.ranking(scores)
    np.testing.assert_array_equal(ranks[:3], [1, 2, 3])
    np.testing.assert_array_equal(passed[0], [False, True, True, False])
    assert rank_routes.select(scores) == "taper+12"
    assert rank_routes.select(scores, checked=False) == "straight"
    scores[0, 2] = 3.
    assert rank_routes.select(scores, checked=False) == "spinhold"
    np.testing.assert_array_equal(shortlist.ranking(scores)[0], ranks)


def test_a_different_good_path_in_each_list_is_not_one_shared_path_or_a_replacement():
    ranks = np.array([[[1, 2, 3], [2, 1, 3], [1, 2, 3], [2, 1, 3]]])
    good = np.array([[True, True, False]])
    passed = ranks > 1
    masks = report.masks(ranks, passed, ranks == 2, ranks == 1, 1)
    assert report.coverage(good, masks["listed"])[0, 0] == 4
    for key in ("kept", "chosen", "shared", "shared_kept"):
        assert report.coverage(good, masks[key])[0, 0] == 0
    masks = report.masks(ranks, passed, ranks == 2, ranks == 1, 2)
    assert report.coverage(good, masks["shared"])[0, 0] == 1
    assert report.coverage(good, masks["shared_kept"])[0, 0] == 0


def test_permutation_moves_whole_lists_and_recomputes_donors_for_each_resample():
    good = np.array([[True, False], [False, True], [True, True], [False, False]])
    offers = np.array([[[1, 0]] * 4, [[0, 1]] * 4, [[1, 0], [0, 1]] * 2, [[0, 0]] * 4], dtype=bool)
    complete = np.array([True, True, True, False])
    weights = np.array([[1., 1., 1., 1.], [2., 0., 1., 1.]])
    for lists in (offers, offers.all(axis=1, keepdims=True)):
        result = report.estimates(report.coverage(good, lists), complete, weights)
        for i, w in enumerate(weights):
            draws = np.repeat(np.flatnonzero(complete), w[complete].astype(int))
            expected = [sum((good[r] & lists[d]).any(axis=1).sum() for r, d in zip(draws, donors, strict=True))
                        for donors in permutations(draws)]
            np.testing.assert_allclose(result["shuffled"][i], np.mean(expected))
            np.testing.assert_allclose(result["gain"][i], expected[0] - np.mean(expected))
