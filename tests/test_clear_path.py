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
