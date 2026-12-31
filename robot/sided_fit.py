"""Exp407. Predict using the two sides of each proposed segment or the same pairs sorted by distance."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import family_fit, leg_trial, set_fit

FITS = ("fold", "foldpair", "sided", "sidedpair")
METHODS = ("own", "swap", *FITS)
EXTRA = 3 * 3 * 2 * 2  # sources, segments, sides, distance and presence


def folded(pairs):
    left, right = pairs[..., 0, :], pairs[..., 1, :]
    nearer = right[..., 0] < left[..., 0]
    tie = (right[..., 0] == left[..., 0]) & (right[..., 1] > left[..., 1])
    return np.where((nearer | tie)[..., None, None], pairs[..., ::-1, :], pairs)


def design(inputs, method):
    base, extra = inputs[..., :-EXTRA], inputs[..., -EXTRA:]
    if method in ("own", "swap"):
        return base
    pairs = extra.reshape(*extra.shape[:-1], -1, 2, 2)
    if method in ("fold", "foldpair"):
        pairs = folded(pairs)
    elif method not in ("sided", "sidedpair"):
        raise ValueError(method)
    if not np.array_equal(pairs[..., 0].min(axis=-1), base[..., -pairs.shape[-3]:]):
        raise ValueError("changed unsigned distance")
    return np.concatenate((base, pairs.reshape(extra.shape)), axis=-1)


def examples(root):
    from robot import guard_report, post_pair_report, rank_routes, region_report

    old, labels, seeds = set_fit.examples(root)
    histories = {}
    for source in ("exp360", "exp390", "exp403"):
        batch = post_pair_report.load(root / source / "train/histories.npz")
        if histories.keys() & batch.keys():
            raise ValueError("duplicate training history")
        histories.update(batch)
    rows = guard_report.read(root / "exp403/departures.tsv")
    inputs = np.stack([rank_routes.replay(histories.pop(region_report.key(r)), sides=True).inputs for r in rows])
    if histories:
        raise ValueError("unused training history")
    np.testing.assert_array_equal(family_fit.mark_default(design(inputs, "own")), old)
    return inputs, labels, seeds


def train(directory, out):
    leg_trial.controller(directory)
    inputs, labels, seeds = examples(directory.parent)
    for name in ("fold", "sided"):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=False)
        x = family_fit.mark_default(design(inputs, name))
        family_fit.fit(folder, x, {name: labels["own"], name + "pair": labels["swap"]}, seeds)


def score(inputs, *, predictor, method):
    return predictor(design(inputs, method))


def predictors(root, out):
    models = {}
    for method in METHODS:
        folder = out / method.removesuffix("pair") if method in FITS else root / "exp403"
        with np.load(folder / f"{method}.npz") as z:
            predictor = family_fit.Predictor(z, method, fits=METHODS)
            if method == "own":
                seeds = z["seeds"]
            np.testing.assert_array_equal(seeds, z["seeds"])
            if method in ("own", "fold", "sided"):
                mean, scale = z["mean"], z["scale"]
            else:
                np.testing.assert_array_equal(mean, z["mean"])
                np.testing.assert_array_equal(scale, z["scale"])
            models[method] = partial(score, predictor=predictor, method=method)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and frozen exp403")
    parser.add_argument("out", type=Path, help="exp407")
    args = parser.parse_args()
    train(args.directory, args.out)
