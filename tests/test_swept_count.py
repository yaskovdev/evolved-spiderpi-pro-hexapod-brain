import numpy as np
import pytest

from robot import body_query, swept_count as count
from robot import swept_count_fit as training


def test_one_post_near_several_footprints_counts_only_once_on_a_path():
    points = np.array([[[0., 0.], [.1, 0.], [.75, 0.]]])
    sites = np.array([[.05, 0.], [.75, 0.], [.45, .7]])
    result = count.integral(points, sites, np.array([.4, .5, 2.]), np.array([.1, .2, .3]))
    np.testing.assert_allclose(result[:, 0], [.9, .5, 1.3, .9, .3])
    assert count.actual(points, sites).tolist() == [2]


def test_two_partial_visits_can_cover_different_quarters_of_the_same_cell():
    points = np.array([[[-.31, 0.], [.31, 0.]], [[-.31, 0.], [-.31, 0.]]])
    result = count.integral(points, np.zeros((1, 2)), np.ones(1), np.array([.8]))
    np.testing.assert_allclose(result[:, 0], [1., .5, 1., 0., .8])
    np.testing.assert_allclose(result[:, 1], [.5, .5, 1., 0., .4])


def test_training_counts_keep_multiplicity_and_do_not_wrap_at_the_map_edges():
    sites = np.array([[-.35, -1.2], [-.31, -1.16], [2.85, 1.], [0., 1.2], [-.36, 0.], [0., 0.]])
    ids = count.cells(sites)
    np.testing.assert_allclose(count.CENTRES[ids], [[-.325, -1.175], [-.325, -1.175], [.025, .025]])
    with pytest.raises(ValueError, match="outside"):
        count.covered(np.array([[2.6, .3]]))


def test_swept_estimates_choose_on_rounded_count_then_length_then_menu_order():
    _, lengths = body_query.queries(1.2)
    scores = np.ones((5, len(lengths)))
    wide = body_query.ROUTES.index("wide+84")
    scores[0, wide] -= 1e-12
    scores[1, wide] -= 1e-9
    scores[2, 1:3] = 0.
    chosen = count.choose(scores, lengths)
    assert chosen["tube"] == "straight" and chosen["peak"] == "wide+84"
    assert chosen["repeat"] == body_query.ROUTES[1]
    scores[0, 1] = np.nan
    with pytest.raises(ValueError, match="estimates"):
        count.choose(scores, lengths)


def test_count_loss_samples_area_but_keeps_empty_surveys_and_repeated_centres():
    import torch

    ids = np.array([[0, 0], [-1, -1], [1, -1]])
    rates = torch.tensor([[.5, .5], [1., 1.], [2., 2.]], dtype=torch.float64)
    batch, sample, row, site = next(training.batches(ids, 2, 448, epochs=1))
    log = rates.log()
    loss = training.objective(log[batch[:, None], sample], log[row, site], 2)
    assert float(loss) == pytest.approx((7. - 2 * np.log(.5) - np.log(2.)) / 3)
