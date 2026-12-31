"""Exp408. Check a proposed change with and without the camera obstacle features."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from robot import family_fit, leg_trial, rank_fit, set_fit

FITS = ("mute", "visible", "hidden", "average", "agree")
METHODS = ("swap", *FITS)
# Camera bins, remaining-site flag and the two triples of camera path distances.
CAMERA = np.r_[24:39, 42:48]


def masked(inputs, mean):
    result = inputs.copy()
    result[..., CAMERA] = mean[CAMERA]
    return result


def copies(x, y, mean, *, shared):
    hidden = masked(x, mean)
    if not shared:
        return hidden, y
    # One optimiser update per batch of departures. Point loss averages both views.
    return np.concatenate((x, hidden), axis=1), np.concatenate((y, y), axis=1)


def train(directory, out):
    leg_trial.controller(directory)
    from robot import rank_routes

    root = directory.parent
    x, labels, seeds = set_fit.examples(root)
    with np.load(root / "exp403/swap.npz") as z:
        np.testing.assert_array_equal(seeds, z["seeds"])
        mean, scale = z["mean"], z["scale"]
    np.testing.assert_array_equal(mean, x.mean(axis=(0, 1)))
    np.testing.assert_array_equal(scale, np.maximum(x.std(axis=(0, 1)), .05))
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("mute", "shared"):
        data, y = copies(x, labels["swap"], mean, shared=name == "shared")
        data = (data - mean) / scale
        params = dict(mean=mean, scale=scale, seeds=seeds, menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                      objective=name, camera=CAMERA)
        for seed in rank_fit.SEEDS:
            weights = rank_fit.fit(data, y, seed, point=True)
            params.update({f"point_{seed}_{i}": v for i, v in enumerate(weights)})
            print(name, data.shape, "fitted", seed, flush=True)
        np.savez_compressed(out / f"{name}.npz", **params)


def combine(visible, hidden, *, agree):
    # The default itself can have a different prediction in each view.
    a = visible - visible[..., :1, :]
    b = hidden - hidden[..., :1, :]
    return np.minimum(a, b) if agree else (a + b) / 2


def score(inputs, *, model, method):
    if method == "visible":
        return model(inputs)
    hidden = model(masked(inputs, model.predict.mean))
    if method in ("hidden", "mute"):
        return hidden
    if method not in ("average", "agree"):
        raise ValueError(method)
    return combine(model(inputs), hidden, agree=method == "agree")


def predictors(root, out):
    names = ("swap", "mute", "shared")
    models = {}
    for name in names:
        folder = root / "exp403" if name == "swap" else out
        with np.load(folder / f"{name}.npz") as z:
            models[name] = family_fit.Predictor(z, name, fits=names)
            if name == "swap":
                seeds = z["seeds"]
            else:
                np.testing.assert_array_equal(seeds, z["seeds"])
                np.testing.assert_array_equal(CAMERA, z["camera"])
                np.testing.assert_array_equal(models["swap"].predict.mean, z["mean"])
                np.testing.assert_array_equal(models["swap"].predict.scale, z["scale"])
    result = {"swap": models["swap"]}
    for method in FITS:
        model = models["mute" if method == "mute" else "shared"]
        result[method] = partial(score, model=model, method=method)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and frozen exp403")
    parser.add_argument("out", type=Path, help="exp408")
    args = parser.parse_args()
    train(args.directory, args.out)
