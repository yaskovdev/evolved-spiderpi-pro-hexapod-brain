"""Exp405. Predict any successful route, not a particular distribution over good routes."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from robot import family_fit, leg_trial, opposite_fit, rank_fit

FITS = ("even", "evenpair", "mass", "masspair")
METHODS = ("own", "swap", *FITS)


def set_loss(scores, labels, *, uniform):
    count = labels.sum(dim=1)
    informative = (count > 0) & (count < scores.shape[1])
    log_p = scores.log_softmax(dim=1)
    if uniform:
        value = (log_p * labels).sum(dim=1) / count.clamp_min(1)
    else:
        # Never differentiate a logsumexp over an empty set.
        mask = labels.bool() | ~informative[:, None]
        value = torch.logsumexp(log_p.masked_fill(~mask, -torch.inf), dim=1)
    return -value.masked_fill(~informative, 0.).mean()


def examples(root):
    from robot import guard_report

    source = root / "exp403"
    x, labels, rows, triples = opposite_fit.examples(root, source / "train")
    for name, items in (("departures", rows), ("triples", triples)):
        for item, saved in zip(items, guard_report.read(source / f"{name}.tsv"), strict=True):
            if {k: "" if v is None else str(v) for k, v in item.items()} != saved:
                raise ValueError(f"changed exp403 {name}")
    with np.load(source / "training.npz") as z:
        np.testing.assert_array_equal(z["inputs"], x)
        for name in ("own", "swap"):
            np.testing.assert_array_equal(z[name], labels[name])
    seeds = np.unique([r["seed"] for r in rows])
    rank_fit.check_seeds(seeds)
    return x, {k: labels[k] for k in ("own", "swap")}, seeds


def counts(targets):
    from robot import rank_routes

    for source, labels in targets.items():
        for target, sizes in zip(rank_routes.TARGETS, labels.sum(axis=1).T, strict=True):
            n = labels.shape[1]
            yield dict(source=source, target=target, empty=int((sizes == 0).sum()), single=int((sizes == 1).sum()),
                       multiple=int(((sizes > 1) & (sizes < n)).sum()), full=int((sizes == n).sum()))


def train(directory, out):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    x, labels, seeds = examples(directory.parent)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "sets.tsv", list(counts(labels)))
    for method in FITS:
        print(method, flush=True)
        y = labels["swap" if method.endswith("pair") else "own"]
        loss = partial(set_loss, uniform=method.startswith("even"))
        params = rank_fit.parameters(x, y, seeds, methods=("rank",), rank_loss=loss)
        np.savez_compressed(out / f"{method}.npz", **params, objective=method)


def predictors(root, out):
    models = {}
    for name in METHODS:
        folder = out if name in FITS else root / "exp403"
        with np.load(folder / f"{name}.npz") as z:
            models[name] = family_fit.Predictor(z, name, fits=METHODS, scoring="rank" if name in FITS else "point")
            if name == "own":
                seeds = z["seeds"]
            np.testing.assert_array_equal(z["seeds"], seeds)
            np.testing.assert_array_equal(z["mean"], models["own"].predict.mean)
            np.testing.assert_array_equal(z["scale"], models["own"].predict.scale)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and frozen exp403")
    parser.add_argument("out", type=Path, help="exp405")
    args = parser.parse_args()
    train(args.directory, args.out)
