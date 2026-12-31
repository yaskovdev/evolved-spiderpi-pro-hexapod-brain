import numpy as np
import pytest
import torch

from robot import family_fit, outcome_bank as bank


def test_ratio_normalises_each_fit_before_averaging_and_shares_weights_across_actions():
    rows = np.array([[1., 0.], [0., 1.]])
    features = bank.table_features(rows)
    scores = np.array([[np.sqrt(2.) * np.log(3.), 0., 1200.], [0., 0., -1200.]])
    weights = bank.distributions(scores, features)
    np.testing.assert_allclose(weights, [.625, .375])
    np.testing.assert_allclose(weights @ rows, [.625, .375])


def test_equal_odds_reproduce_prior_including_repeated_rows_and_group_their_mass():
    x = np.zeros((3, 2, 1))
    good, bad = [1, 1, 1, 1], [0, 0, 0, 0]
    model = bank.Bank(x, np.array([[good, bad], [bad, good], [good, bad]]))
    odds = bank.distributions(np.zeros((3, 9)), model.features)
    np.testing.assert_allclose(odds @ model.tables, model.prior)
    assert bank.effective(odds, model.groups) == pytest.approx((3., 9 / 5))


def test_nearest_ties_keep_training_order_including_repeated_slots():
    values = np.array([[1., 0.], [0., 1.], [0., 1.], [-1., 0.], [.5, .5]])
    np.testing.assert_array_equal(bank.closest(values, np.zeros(2), count=4), [4, 0, 1, 2])


def test_independent_tables_are_drawn_with_replacement_from_the_entire_bank(monkeypatch):
    tables = np.array([[1., 1.], [-1., 1.], [.5, 1.]])

    def draw(n, shape):
        assert n == 3 and shape == (2,)
        return torch.tensor([2, 2])

    monkeypatch.setattr(torch, "randint", draw)
    scores = torch.tensor([[2., 1.], [1., -1.]])
    value = bank.contrastive_loss(tables)(scores, torch.tensor(tables[:2]))
    expected = np.logaddexp(0., [-3., 2., 2., -.5]).mean()
    assert value.item() == pytest.approx(expected)


def test_recorded_and_online_queries_keep_the_default_flag_and_identical_inputs():
    rng = np.random.default_rng(421)
    data = rng.normal(size=(65, 2, 3))
    data[1] = data[0]
    data[:, 1, 2] *= .001
    flags = rng.integers(2, size=(65, 2, 3))
    clear, hit, extra = np.moveaxis(flags, -1, 0)
    y = np.stack([clear, hit, clear * hit, hit | extra], axis=-1)
    model = bank.Bank(family_fit.mark_default(data), y)
    model.models = {name: [[rng.normal(size=shape) for shape in
                           ((5, 8), (5,), (5, 5), (5,), (width, 5), (width,))] for _ in range(3)]
                    for name, width in (("whole", 8), ("ratio", 9))}
    np.testing.assert_array_equal(model.query(data[0]), model.design[0])
    scores, counts = model.forecast(data[0])
    np.testing.assert_array_equal(scores, model.forecast(data[1])[0])
    np.testing.assert_array_equal(scores[-1], model(data[1]))
    clear, hit, clean, load = scores[-1].T
    assert np.all(clean <= np.minimum(clear, hit)) and np.all(hit <= load)
    assert 1 <= counts[1] <= counts[0] <= 65


def test_forecast_score_includes_the_default_and_last_route_but_not_failed_searches():
    from robot import bank_choices, bank_report, rank_routes

    n = len(rank_routes.MENU)
    scores = np.zeros((len(bank_choices.FORECASTS), n, 4))
    scores[:, :, 0] = 1.
    row = dict(departure=1, touch=1, clean=1 << (n - 1))
    result = bank_report.losses(row, scores)
    assert result["contact_ratio"] == result["clean_whole"] == pytest.approx(1 / n)
    scores[:, 0, 0] = 0.
    scores[:, -1, 2] = 1.
    assert set(bank_report.losses(row, scores).values()) == {0.}
    assert set(bank_report.losses(dict(departure=0), None).values()) == {None}
    with pytest.raises(ValueError, match="unmatched"):
        bank_report.losses(row, None)
