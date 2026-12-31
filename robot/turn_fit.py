"""Exp389. Point estimates of the four events for each offered continuation on Scatter only."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from robot import leg_trial, rank_fit, turn_data


def training(source, out):
    from robot import turn_choice

    groups, histories = turn_data.index(source, "train")
    windows = turn_data.load(out / "train-turns.npz")
    expected = {(*key, first) for key, g in groups.items()
                for first, _, _, _, tick in turn_data.pairs(g, "train") if tick is not None}
    if windows.keys() != expected:
        raise ValueError("wrong Scatter training offers")
    rank_fit.check_seeds([key[2] for key in histories])
    keys, x, y = [], [], []
    for k, features in turn_data.replay(histories, windows, "train"):
        g = groups[k[:3]]
        x.append(features["update"])
        pair = [g[arm] for arm in turn_choice.PAIRS[k[3]]]
        y.append([[1 - int(r["touch"]), int(r["hit"]), int(r["clean"]), int(r["any_load"])] for r in pair])
        keys.append((k[2], k[3]))
    if len(keys) != len(expected):
        raise ValueError("unreplayed training history")
    widths = [features[m].shape[1] for m in turn_choice.METHODS]
    return np.stack(x), np.array(y), np.array(keys), np.array(widths)


def train(source, out):
    from robot import rank_routes, turn_choice

    torch.set_num_threads(1)
    x, y, keys, widths = training(source, out)
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(.05, x.std(axis=(0, 1)))
    design = (x - mean) / scale
    print(len(keys), "pairs on", len(np.unique(keys[:, 0])), "draws, different outcomes",
          np.ptp(y, axis=1).sum(axis=0), "widths", widths, flush=True)
    data = dict(mean=mean, scale=scale, widths=widths, keys=keys, targets=rank_routes.TARGETS,
                methods=turn_choice.METHODS)
    for method, width in zip(turn_choice.METHODS, widths, strict=True):
        for seed in rank_fit.SEEDS:
            params = rank_fit.fit(design[:, :, :width], y, seed, point=True)
            data.update({f"{method}_{seed}_{i}": w for i, w in enumerate(params)})
            print("fitted", method, seed, flush=True)
    np.savez_compressed(out / "models.npz", **data)


class Predictor:
    def __init__(self, data, method):
        from robot import rank_routes, turn_choice

        keys = data["keys"]
        rank_fit.check_seeds(np.unique(keys[:, 0]))
        if len(np.unique(keys, axis=0)) != len(keys) or not set(keys[:, 1]) <= turn_choice.PAIRS.keys():
            raise ValueError("repeated or non-training pair")
        np.testing.assert_array_equal(data["targets"], rank_routes.TARGETS)
        np.testing.assert_array_equal(data["methods"], turn_choice.METHODS)
        width = data["widths"][turn_choice.METHODS.index(method)]
        self.mean, self.scale = data["mean"][:width], data["scale"][:width]
        self.weights = [[data[f"{method}_{s}_{i}"] for i in range(6)] for s in rank_fit.SEEDS]

    def __call__(self, inputs):
        x = (inputs - self.mean) / self.scale
        return np.mean([expit(rank_fit.forward(x, w)) for w in self.weights], axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("source", type=Path, help="exp360/train")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    train(args.source, args.out)
