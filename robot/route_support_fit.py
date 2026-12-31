"""Exp414. Keep the training departures, gain targets and fitter of exp410."""
import argparse
from pathlib import Path

import numpy as np

from robot import family_fit, leg_trial, rank_fit, regret_fit

FITS = ("paired", "sweep", "history")


def examples(root):
    from robot import guard_report, post_pair_report, rank_routes, region_report, route_support

    old = root / "exp410"
    x, targets, rows = regret_fit.examples(root)
    with np.load(old / "training.npz") as ref:
        np.testing.assert_array_equal(x, ref["inputs"])
        np.testing.assert_array_equal(targets["paired"], ref["paired"])
    histories = {}
    for source in ("exp390", "exp403", "exp404"):
        batch = post_pair_report.load(root / source / "train/histories.npz")
        if histories.keys() & batch.keys():
            raise ValueError("overlapping training histories")
        histories.update(batch)
    features = {name: [] for name in route_support.METHODS}
    for row, ref in zip(rows, guard_report.read(old / "departures.tsv"), strict=True):
        if {k: str(v) for k, v in row.items()} != ref:
            raise ValueError("different training set")
        history = histories.pop(region_report.key(row))
        scan = rank_routes.replay(history)
        np.testing.assert_array_equal(family_fit.mark_default(scan.inputs), x[row["row"]])
        for name in features:
            features[name].append(route_support.inputs(scan, history[0], history[1][:, 4:11], name))
    seeds = np.unique([r["seed"] for r in rows])
    rank_fit.check_seeds(seeds)
    with np.load(old / "paired.npz") as ref:
        np.testing.assert_array_equal(seeds, ref["seeds"])
    if (len(rows), len(seeds)) != (2290, 578):
        raise ValueError("unexpected number of training draws")
    return {k: family_fit.mark_default(np.stack(v)) for k, v in features.items()}, targets["paired"], seeds


def train(directory, out):
    leg_trial.controller(directory)
    features, y, seeds = examples(directory.parent)
    print(len(y), "departures and", len(seeds), "draws matched exp410", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    for name, x in features.items():
        print(name, x.shape, flush=True)
        params = rank_fit.parameters(x, y, seeds, methods=("rank",), rank_loss=regret_fit.loss)
        np.savez_compressed(out / f"{name}.npz", **params, objective=name)


def predictors(root, out):
    models = {}
    for name in FITS:
        source = root / "exp410" if name == "paired" else out
        with np.load(source / f"{name}.npz") as z:
            models[name] = regret_fit.Predictor(z, name, fits=FITS, scoring="rank")
            if name == "paired":
                seeds = z["seeds"]
            else:
                np.testing.assert_array_equal(z["seeds"], seeds)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390, exp403, exp404 and exp410")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.directory, args.out)
