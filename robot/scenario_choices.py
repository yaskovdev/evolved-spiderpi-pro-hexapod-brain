"""Exp377. Retrieve complete training menus from a delivered sweep, not a test map."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from robot import decoy_trial, leg_trial, rank_choices, rank_fit, rank_trial, spread_choices

METHODS = ("sides", "pool", "split", "near", "blind")
K = 32
TRAINING = {
    "histories.npz": "2ec71a41e189bf7bb6f1e4e1e26b8bde90dae9f676667ecd78a04789b0305999",
    "audit.tsv": "2719b45656dac7cb925ebee26c26487803f060f928045ad475471205b0c89f99",
    "returns.tsv": "14711974809058cfcb16c96f93c944a6fec455afad8f850cb0f4d73333c21c2a",
}


def training_sides(seeds):
    rank_fit.check_seeds(seeds)
    layouts = {s: name for _, name, s in rank_trial.keys("train")}
    left = []
    for seed in seeds:
        _, posts, _, _ = rank_trial.draw(int(seed), layouts[seed])
        left.append(min(posts, key=lambda p: abs(p[1]))[1] >= 0.)
    return np.array(left)


def robust(gains):
    """Subtract the baseline in each room before taking the worse group."""
    return gains.mean(axis=1).min(axis=0)


class Library:
    def __init__(self, x, y, seeds, left, scale, k=K):
        from robot import rank_routes

        order = np.argsort(seeds)
        self.seeds = seeds[order]
        self.k = k
        self.left = left[order]
        if (len(np.unique(seeds)) != len(seeds) or k < 1 or
                min(self.left.sum(), (~self.left).sum()) <= k):
            raise ValueError("need distinct training rooms and enough neighbours after self exclusion")
        self.scale = scale
        self.x = x[order] / scale
        self.full = self.x.reshape(len(x), -1)
        self.plan = self.x[:, :, :rank_routes.PLAN].reshape(len(x), -1)
        outcomes = y[order].astype(float)
        self.gains = outcomes - outcomes[:, :1]
        self.partition = np.random.default_rng(377).permutation(2 * k).reshape(2, k)

    def limits(self):
        d = cdist(self.full, self.full)
        np.fill_diagonal(d, np.inf)
        return np.array([np.percentile(np.partition(d[:, side], self.k - 1, axis=1)[:, self.k - 1], 95)
                         for side in (self.left, ~self.left)])

    def neighbours(self, distances):
        order = distances.argsort(kind="stable")
        left = self.left[order]
        return np.stack((order[left][:self.k], order[~left][:self.k])), order[:2 * self.k]

    def lookup(self, inputs):
        from robot import rank_routes

        if inputs.shape != self.x.shape[1:] or not np.all(np.isfinite(inputs)):
            raise ValueError("expected a complete, finite menu")
        x = inputs / self.scale
        d = cdist(x.reshape(1, -1), self.full)[0]
        groups, near = self.neighbours(d)
        blind, _ = self.neighbours(cdist(x[:, :rank_routes.PLAN].reshape(1, -1), self.plan)[0])
        shuffled = np.sort(groups.ravel())[self.partition]
        scores = dict(sides=robust(self.gains[groups]), pool=self.gains[groups].mean(axis=(0, 1)),
                      split=robust(self.gains[shuffled]), near=self.gains[near].mean(axis=0),
                      blind=robust(self.gains[blind]))
        return scores, d[groups[:, -1]]

    def __call__(self, inputs):
        return self.lookup(inputs)[0]["sides"]


def library(root):
    path = root / "exp360/train"
    for name, digest in TRAINING.items():
        if sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"not the frozen training archive: {name}")
    predictors = spread_choices.models(root)
    x, y, seeds = rank_fit.training(path)
    with np.load(path.parent / "models.npz") as z:
        np.testing.assert_array_equal(seeds, z["seeds"])
    return Library(x, y, seeds, training_sides(seeds), predictors["rank"].scale), predictors


def choose(prefixes, bank, predictors):
    from robot import rank_routes

    limits = bank.limits()
    rows, inputs, _ = rank_choices.choose(prefixes, predictors)
    for row, x in zip(rows, inputs, strict=True):
        scores, radii = bank.lookup(x)
        row.update({m: rank_routes.select(scores[m]) for m in METHODS})
        row.update(left_radius=radii[0], right_radius=radii[1], far=int(np.any(radii > limits)))
    return rows, inputs


def examples(rows):
    seen = {}
    for i, r in enumerate(rows):
        draws = seen.setdefault(r["layout"].split("-")[-1], set())
        if r["sides"] != "spinhold" and r["seed"] not in draws and len(draws) < 2:
            draws.add(r["seed"])
            yield i


def main(directory, out, pilot, online):
    leg_trial.controller(directory)
    from robot import region_report
    from robot.mat_replay import write

    root = out.parent
    bank, models = library(root)
    rows, inputs = choose(spread_choices.histories(root, pilot), bank, models)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "choices.tsv", rows)
    print(len(rows), "decisions from delivered histories", flush=True)
    if online:
        test, rooms = spread_choices.sources(root, pilot)
        checked = []
        for i in examples(rows):
            row = rows[i]
            key = region_report.key(row)
            twin = decoy_trial.alternatives(key)
            changed = rank_choices.online(directory, rooms if twin else test, key, bank, row["sides"], inputs[i],
                                          make_scene=decoy_trial.scene if twin else rank_trial.scene)
            checked.append(dict(**row, changed=int(changed)))
        if checked:
            write(out / "online.tsv", checked)
        print(len(checked), "replacements checked online", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path, help="alongside exp360 and exp374")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.pilot, args.online)
