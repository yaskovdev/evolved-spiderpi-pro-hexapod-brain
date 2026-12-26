import numpy as np

from spider import ensemble, planner2d


def run(params, hidden, inputs, outputs, xs):
    """The reflex's outputs before their tanh at each of xs, its hidden state carried along."""
    k = hidden * (inputs + hidden)
    w_in = params[:k].reshape(hidden, inputs + hidden)
    w_out = params[k:k + outputs * (hidden + 1)].reshape(outputs, hidden + 1)
    h, seen = np.zeros(hidden), []
    for x in xs:
        h = np.tanh(w_in @ np.concatenate([x, h]))
        seen.append(w_out[:, 0] + w_out[:, 1:] @ h)
    return np.array(seen)


def test_the_ensemble_outputs_the_mean_of_its_brains_before_the_tanh():
    hidden = 4
    size = planner2d.reflex_size(True, True, True, hidden=hidden, near=True, sleep=True)
    *_, units, _, sleep, _ = planner2d.layout(size, hidden)
    outputs = 3 + sleep
    inputs = (size - planner2d.FORGET_PARAMETERS - outputs * (units + 1)) // units - units
    rng = np.random.default_rng(1)
    tail = rng.normal(size=planner2d.FORGET_PARAMETERS)
    brains = [np.concatenate([rng.normal(size=size - tail.size), tail]) for _ in range(3)]
    params, merged_hidden = ensemble.merged(brains, hidden)
    assert merged_hidden == 3 * hidden
    assert np.array_equal(params[-tail.size:], tail)
    xs = rng.normal(size=(20, inputs))
    mean = np.mean([run(b, hidden, inputs, outputs, xs) for b in brains], axis=0)
    assert np.allclose(run(params, merged_hidden, inputs, outputs, xs), mean)
