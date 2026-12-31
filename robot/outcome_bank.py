"""Exp421. Compare predicting all outcomes directly with weighting whole training tables."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
import torch
from torch.nn import functional as F

from robot import family_fit, leg_trial, rank_fit

METHODS = ("prior", "closest", "whole", "ratio")


def examples(source):
    from robot import guard_report, rank_routes

    with np.load(source / "training.npz") as data:
        rows = data["practice"]
        keys = data["keys"][rows]
        x, y = data["inputs"][rows], data["labels"][rows]
        paired = data["paired"][rows]
    if (x.shape != (2064, len(rank_routes.MENU), 49) or y.shape != (*x.shape[:2], len(rank_routes.TARGETS))
            or not np.array_equal(rows[:1134], np.arange(1134)) or not (keys[:1134, 0] == "old").all()):
        raise ValueError("wrong Practice population")
    for key, pair, row in zip(keys[1134:], paired[1134:], guard_report.read(source / "slots.tsv"), strict=True):
        if (tuple(key) != tuple(row[k] for k in ("practice", "condition", "layout", "seed"))
                or pair != int(row["practice_pair"])):
            raise ValueError("changed Practice slot")
    clear, hit, clean, load = np.moveaxis(y, -1, 0)
    if not np.isin(y, (0, 1)).all() or np.any(clean != clear * hit) or np.any(hit > load):
        raise ValueError("inconsistent training table")
    seeds = np.unique(keys[:, -1].astype(int))
    rank_fit.check_seeds(seeds)
    with np.load(source / "practice.npz") as old:
        np.testing.assert_array_equal(old["seeds"], seeds)
        np.testing.assert_array_equal(old["menu"], rank_routes.MENU)
        np.testing.assert_array_equal(old["targets"], rank_routes.TARGETS)
        np.testing.assert_array_equal(old["mean"], x.mean(axis=(0, 1)))
        np.testing.assert_array_equal(old["scale"], np.maximum(x.std(axis=(0, 1)), .05))
    return x, y


def table_features(tables):
    # The last output learns the input-dependent intercept in the binary classifier.
    centred = (tables - tables.mean(axis=0)) / np.sqrt(tables.shape[1])
    return np.column_stack((centred, np.ones(len(centred))))


def contrastive_loss(bank):
    tables = torch.as_tensor(bank, dtype=torch.float32)

    def loss(scores, matched):
        independent = tables[torch.randint(len(tables), (len(matched),))]
        positive = (scores * matched).sum(dim=1)
        negative = (scores * independent).sum(dim=1)
        return .5 * (F.softplus(-positive) + F.softplus(negative)).mean()

    return loss


def distributions(scores, features):
    return softmax(scores @ features.T, axis=1).mean(axis=0)


def effective(weights, groups):
    combined = np.bincount(groups, weights)
    return 1 / (weights @ weights), 1 / (combined @ combined)


def closest(design, query, count=64):
    distances = cdist(query[None], design, metric="sqeuclidean")[0]
    return distances.argsort(kind="stable")[:count]


class Bank:
    def __init__(self, x, y):
        flat = x.reshape(len(x), -1)
        self.mean = flat.mean(axis=0)
        self.scale = np.maximum(flat.std(axis=0), .05)
        self.design = (flat - self.mean) / self.scale
        self.shape = y.shape[1:]
        self.tables = y.reshape(len(y), -1).astype(float)
        self.prior = self.tables.mean(axis=0)
        self.features = table_features(self.tables)
        self.groups = np.unique(self.tables, axis=0, return_inverse=True)[1].ravel()

    def fit(self):
        torch.set_num_threads(1)
        params = dict(mean=self.mean, scale=self.scale, tables=self.tables)
        loss = contrastive_loss(self.features)
        for method, targets in (("whole", self.tables), ("ratio", self.features)):
            for seed in rank_fit.SEEDS:
                weights = rank_fit.fit(self.design, targets, seed, point=method == "whole", rank_loss=loss)
                params.update({f"{method}_{seed}_{i}": p for i, p in enumerate(weights)})
                print("fitted", method, seed, flush=True)
        return params

    def load(self, data):
        for name in ("mean", "scale", "tables"):
            np.testing.assert_array_equal(getattr(self, name), data[name])
        self.models = {m: [[data[f"{m}_{s}_{i}"] for i in range(6)] for s in rank_fit.SEEDS]
                       for m in ("whole", "ratio")}
        return self

    def query(self, inputs):
        return (family_fit.mark_default(inputs).ravel() - self.mean) / self.scale

    def scores(self, x, method):
        return np.stack([rank_fit.forward(x, w) for w in self.models[method]])

    def weights(self, x):
        return distributions(self.scores(x, "ratio"), self.features)

    def ratio(self, x):
        weights = self.weights(x)
        values = (weights @ self.tables).reshape(self.shape)
        clear, hit, clean, load = values.T
        if (not np.isfinite(values).all() or np.any(clean > np.minimum(clear, hit) + 1e-12)
                or np.any(hit > load + 1e-12) or values.max() > 1 + 1e-12 or values.min() < 0):
            raise ValueError("inconsistent weighted probabilities")
        return values, effective(weights, self.groups)

    def forecast(self, inputs):
        x = self.query(inputs)
        ratio, counts = self.ratio(x)
        neighbours = self.tables[closest(self.design, x)].mean(axis=0)
        whole = expit(self.scores(x, "whole")).mean(axis=0)
        return np.stack((self.prior, neighbours, whole, ratio.ravel())).reshape(-1, *self.shape), counts

    def __call__(self, inputs):
        return self.ratio(self.query(inputs))[0]


def load(root, out):
    with np.load(out / "bank.npz") as data:
        return Bank(*examples(root / "exp420")).load(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside the locked exp420 training data")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    bank = Bank(*examples(args.directory.parent / "exp420"))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "bank.npz", **bank.fit())
