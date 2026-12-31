"""Exp416. Predict outcomes alone or jointly with the simulated clearance of the proposed line."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from torch.nn import functional as F

from robot import family_fit, leg_trial, rank_fit, route_support_fit

METHODS = ("outcome", "bands", "shuffle")
EDGES = (-.10, -.05, 0., .05, .10)


def labels(outcomes, gaps):
    if outcomes.shape != (*gaps.shape, 4) or not np.isfinite(gaps).all():
        raise ValueError("missing clearance or outcome")
    clear, hit, clean, load = np.moveaxis(outcomes, -1, 0)
    if not np.isin(outcomes, (0, 1)).all() or np.any(hit > load) or np.any(clean != clear * hit):
        raise ValueError("inconsistent landing")
    # Within each band: clear / contact, then no load / incidental load / hit.
    result = 3 * (1 - clear) + load + hit
    bands = np.searchsorted(EDGES, gaps, side="left")
    shuffle = np.random.default_rng(416).permutation(bands)
    return dict(outcome=result, bands=6 * bands + result, shuffle=6 * shuffle + result)


def loss(scores, targets):
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten(0, 1))


def marginals(probabilities):
    n = probabilities.shape[-1]
    if n not in (6, 36) or not np.all(probabilities >= 0.) or not np.all(
            abs(probabilities.sum(axis=-1) - 1.) < 1e-12):
        raise ValueError("invalid class probabilities")
    joint = probabilities.reshape(*probabilities.shape[:-1], n // 6, 2, 3)
    outcomes = joint.sum(axis=-3)
    clear = outcomes[..., 0, :].sum(axis=-1)
    hit = outcomes[..., 2].sum(axis=-1)
    clean = outcomes[..., 0, 2]
    load = hit + outcomes[..., 1].sum(axis=-1)
    positive = joint[..., 3:, :, :].sum(axis=(-3, -2, -1)) if n == 36 else None
    return np.stack((clear, hit, clean, load), axis=-1), positive


def examples(root, out):
    from robot import guard_report, rank_routes, region_report

    rows = guard_report.read(root / "exp410/departures.tsv")
    with np.load(out / "labels.npz") as z:
        np.testing.assert_array_equal(z["keys"], [region_report.key(r) for r in rows])
        np.testing.assert_array_equal(z["menu"], rank_routes.MENU)
        np.testing.assert_array_equal(z["targets"], rank_routes.TARGETS)
        outcomes, gaps = z["outcomes"], z["gaps"]
    original = []
    for name in ("loose", "lane"):
        with np.load(root / f"exp404/{name}/training.npz") as z:
            original.append(z[name])
    np.testing.assert_array_equal(outcomes, np.concatenate(original))
    features, _, seeds = route_support_fit.examples(root)
    return features["history"], labels(outcomes, gaps), seeds


def train(directory, out):
    leg_trial.controller(directory)
    root = directory.parent
    x, targets, seeds = examples(root, out)
    print(x.shape, "training examples,", len(seeds), "draws", flush=True)
    for name, classes in targets.items():
        path = out / f"{name}.npz"
        if path.exists():
            raise FileExistsError(path)
        y = np.eye(6 if name == "outcome" else 36, dtype=np.float32)[classes]
        print(name, flush=True)
        data = rank_fit.parameters(x, y, seeds, methods=("rank",), rank_loss=loss)
        with np.load(root / "exp414/history.npz") as old:
            for k in ("mean", "scale", "menu", "targets", "seeds"):
                np.testing.assert_array_equal(data[k], old[k])
        np.savez_compressed(path, **data, objective=name, edges=EDGES)


class Predictor:
    def __init__(self, data, name):
        if name not in METHODS or str(data["objective"]) != name:
            raise ValueError("wrong clearance model")
        np.testing.assert_array_equal(data["edges"], EDGES)
        self.predict = rank_fit.Predictor(data, "rank")
        if any(len(w[-1]) != (6 if name == "outcome" else 36) for w in self.predict.weights):
            raise ValueError("wrong output width")

    def forecast(self, inputs):
        logits = self.predict.members(family_fit.mark_default(inputs))
        return marginals(softmax(logits, axis=-1).mean(axis=0))

    def __call__(self, inputs):
        return self.forecast(inputs)[0]


def predictors(out):
    models = {}
    for name in METHODS:
        with np.load(out / f"{name}.npz") as z:
            models[name] = Predictor(z, name)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.directory, args.out)
