"""Exp449. Two decisions from the same distribution over distinct posts on a path."""
import numpy as np
from scipy.special import expit, softmax

METHODS = ("zero", "mean", "binary", "look")
FITS = ("histogram", "binary", "look")
SEEDS = (449, 1449, 2449)
BINS = 8


def probabilities(x, weights):
    w, a, v, b, u, c, t, d = weights
    h = x @ w.T + a
    h = (h * expit(h)) @ v.T + b
    h = h * expit(h)
    pooled = np.concatenate((h.mean(axis=-2), h.max(axis=-2)), axis=-1)
    hidden = pooled @ u.T + c
    return softmax((hidden * expit(hidden)) @ t.T + d, axis=-1)


def distributions(values):
    from robot import body_query

    if (values.shape[-2:] != (len(body_query.ROUTES), 2 * BINS + 2) or not np.isfinite(values).all()
            or (values < 0.).any() or (values > 1.).any()):
        raise ValueError("invalid path distributions")
    groups = np.split(values, [BINS, BINS + 2], axis=-1)
    if any(not np.allclose(p.sum(axis=-1), 1., rtol=0., atol=1e-10) for p in groups):
        raise ValueError("incomplete probability mass")
    return groups


def choose(values, lengths):
    from robot import body_query

    histogram, binary, look = distributions(values)
    if values.ndim != 2 or lengths.shape != (len(body_query.ROUTES),) or not np.isfinite(lengths).all():
        raise ValueError("expected one menu")
    costs = (-histogram[:, 0], histogram @ np.arange(BINS), -binary[:, 0], -look[:, 0])
    return {m: body_query.ROUTES[np.lexsort((lengths, np.round(cost, 10)))[0]]
            for m, cost in zip(METHODS, costs, strict=True)}


def evaluate(history, predictors):
    from robot import body_query, rank_routes

    features, lengths = body_query.features(history, rank_routes.replay(history))
    x = features.reshape(len(lengths), 25, -1)
    members = np.concatenate([predict(x) for predict in predictors], axis=-1)
    distributions(members)
    return members, lengths, choose(members.mean(axis=0), lengths)
