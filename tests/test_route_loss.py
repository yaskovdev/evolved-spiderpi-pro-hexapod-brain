import numpy as np
import pytest

from robot import route_loss


def test_same_room_and_independent_losses_match_direct_products_with_ties_and_repeats():
    clean = [1, 1, 1, 1, 0]
    miss = [1, 0, 0, 0, 0]
    short = [0, 1, 0, 1, -1]
    long = [0, 0, 0, 1, -8]
    tables = np.array([[short, long, short], [clean, clean, miss], [short, long, short],
                       [long, miss, short], [miss, short, clean]], float)
    w = np.array([.2, .4, .1, .3, 0.])
    means, paired, apart = route_loss.Situations(tables).forecast(w)
    np.testing.assert_allclose(means, np.average(tables, axis=0, weights=w))
    for method, p in ((paired, np.diag(w)), (apart, np.outer(w, w))):
        expected = sum(p[i, j] * np.maximum(a[0] - b[1:], 0.)
                       for i, a in enumerate(tables) for j, b in enumerate(tables))
        np.testing.assert_allclose(method[1:], expected, atol=1e-14)
        np.testing.assert_array_equal(method[0], 0.)
    assert paired[1, 0] == 0 < apart[1, 0]
    assert paired[1, -1] == pytest.approx(2.1)


def test_same_marginals_do_not_imply_the_same_risk_of_spoiling_a_clean_landing():
    good, bad = [1, 1, 1, 1, 0], [0, 0, 0, 0, -3]
    bank = route_loss.Situations(np.array([[good, good, bad], [bad, bad, good]], float))
    means, paired, apart = bank.forecast(np.array([.5, .5]))
    np.testing.assert_array_equal(means[1], means[2])
    np.testing.assert_array_equal(apart[1], apart[2])
    assert paired[1, 2] == 0 and paired[2, 2] == .5 and apart[1, 2] == .25


def test_exposure_can_veto_a_net_gain_and_an_equal_secondary_outcome_can_pass():
    from robot import rank_routes

    means = np.tile([.5, .5, .25, .5, -3.], (len(rank_routes.MENU), 1))
    means[1:3] = [.75, .5, .5, .5, -2.]
    lost = np.zeros_like(means)
    lost[1:3, -1] = 1.5
    assert route_loss.select(means, lost) == "spinhold"
    assert route_loss.select(means, lost, time=False) == rank_routes.MENU[1]
    assert route_loss.select(means) == rank_routes.MENU[1]
    lost[2, -1] = 1.
    assert route_loss.select(means, lost) == rank_routes.MENU[2]
    lost[2, 0] = .25
    assert route_loss.select(means, lost) == "spinhold"
    lost[2, 0] = 0.
    lost[2, 2] = .25
    assert route_loss.select(means, lost) == "spinhold"


def test_forecast_errors_exclude_the_default_and_failed_searches_but_include_clear_misses():
    from robot import protect_report

    values = np.array([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, -2.]])
    risks = np.zeros((3, 3, 5))
    risks[1] = route_loss.losses(values)
    result = protect_report.errors(values, risks, risks[2])
    assert result["new_touch_apart"] == .5 and result["lost_clean_apart"] == 1.
    assert result["extra_s_uniform"] == 2. and result["extra_s_protect"] == 0.
    assert set(protect_report.errors(values[:1], None, risks[2]).values()) == {None}
    with pytest.raises(ValueError, match="unmatched"):
        protect_report.errors(values, None, risks[2])
