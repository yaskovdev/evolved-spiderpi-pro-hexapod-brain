import numpy as np
import pytest

from robot import body_query, clear_path


def test_zero_and_mean_can_disagree_on_the_same_forecast():
    _, lengths = body_query.queries(1.2)
    hist = np.zeros((len(lengths), 8))
    hist[:, 1] = 1.
    hist[1, :3] = [.45, 0., .55]
    binary = np.tile([.1, .9], (len(lengths), 1))
    binary[2] = [.6, .4]
    look = hist.copy()
    look[0] = hist[1]
    values = np.column_stack((hist, binary, look))
    chosen = clear_path.choose(values, lengths)
    assert chosen == dict(zero="taper+12", mean="straight", binary="taper-12", look="straight")
    values[1, 0] = .25
    with pytest.raises(ValueError, match="mass"):
        clear_path.choose(values, lengths)


def test_deployed_pooling_preserves_each_path_and_ignores_sample_order():
    import torch
    from robot.clear_path_fit import Model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(449)
        model = Model(6, 8).double()
    x = np.random.default_rng(449).normal(size=(3, 25, 6))
    params = [p.detach().numpy() for p in model.parameters()]
    expected = model(torch.from_numpy(x)).softmax(-1).detach().numpy()
    np.testing.assert_allclose(clear_path.probabilities(x[:, ::-1], params), expected, atol=1e-12, rtol=0.)


def test_clear_probability_is_averaged_before_choosing_and_scoring():
    from robot import clear_path_report as report

    _, lengths = body_query.queries(1.2)
    hist = np.zeros((3, len(lengths), 8))
    hist[:, 0, 0] = [.6, .6, .0]
    hist[:, 1, 0] = [.5, .5, 1.]
    hist[:, :, 1] = 1. - hist[:, :, 0]
    values = np.concatenate((hist, hist[:, :, :2], hist), axis=-1)
    row = report.consensus(values, lengths)
    assert row["zero"] == "taper+12"
    for seed, member in zip(clear_path.SEEDS, values, strict=True):
        row.update({f"{m}{seed}": path for m, path in clear_path.choose(member, lengths).items()})
    sites = np.array([[.1, .0], [.4, .0], [2., 2.], [2., -2.]])
    info = report.diagnose(("test", "room", 1), row, (values, lengths), sites, 1.2, frequency=.25)
    assert info["agree_zero"] == 0 and not info["clear_zero"]
    assert info["brier_zero"] == pytest.approx((.4**2 + (2 / 3)**2) / len(lengths))
    assert info["brier_constant"] == pytest.approx(.25**2)
    with pytest.raises(ValueError, match="ensemble"):
        report.consensus(values[:2], lengths)
