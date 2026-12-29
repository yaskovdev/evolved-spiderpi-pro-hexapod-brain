"""Exp273 paired lives. Run on the fetched score --each tables, never on an incomplete batch."""
import argparse
import csv
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d

ARMS = ("audit", "sight", "refused")
WORLDS = ("nominal", "robust")
FLATS = (3, 8)
SEEDS = range(2000600, 2000664)


def scores(directory, arm):
    data = {}
    for flat in FLATS:
        for first in range(600, 664, 16):
            path = directory / f"{arm}-{flat}-{first}.tsv"
            with path.open() as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    key = (flat, row.pop("world"), int(row.pop("seed")))
                    if key in data or not first <= key[2] - 2000000 < first + 16:
                        raise ValueError(f"duplicate or misplaced score: {key}")
                    data[key] = {k: float(v) for k, v in row.items()}
    order = [(f, w, s) for f in FLATS for w in WORLDS for s in SEEDS]
    if set(order) != data.keys():
        raise ValueError(f"incomplete or unexpected lives: {set(order) ^ data.keys()}")
    columns = {k: np.array([data[key][k] for key in order]).reshape(4, -1) for k in data[order[0]]}
    columns["died"] = (columns["end"] <= 0).astype(int)
    return columns


def report(directory):
    arms = {name: scores(directory, name) for name in ARMS}
    base = arms["audit"]
    draws = np.random.default_rng(273).integers(0, len(SEEDS), (10000, len(SEEDS)))
    settings, deltas, paired = [], [], []
    for name, arm in arms.items():
        np.testing.assert_array_equal(base["start"], arm["start"])
        for j, (flat, world) in enumerate((f, w) for f in FLATS for w in WORLDS):
            start = arm["start"][j]
            lie = np.minimum(start, forage2d.LYING_DRAIN * 1800 / 600)
            settings.append(dict(flat=flat, world=world, arm=name, energy=arm["fitness"][j].mean(),
                                 deaths=arm["died"][j].sum(), still=-start.mean(), lie=-lie.mean(),
                                 lie_deaths=(lie == start).sum(), **{k: int(arm[k][j].sum())
                                 for k in ("looks", "unmatched", "steered", "meals")}))
            for i, seed in enumerate(SEEDS):
                paired.append(dict(flat=flat, world=world, arm=name, seed=seed, energy=arm["fitness"][j, i],
                                   change=arm["fitness"][j, i] - base["fitness"][j, i],
                                   died=arm["died"][j, i], base_died=base["died"][j, i]))
        for key in ("fitness", "died"):
            diff = arm[key] - base[key]
            lo, hi = np.percentile(diff.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5])
            deltas.append(dict(arm=name, metric=key, mean=arm[key].mean(), change=diff.mean(), lo=lo, hi=hi,
                               higher=(diff > 0).sum(), lower=(diff < 0).sum(), tied=(diff == 0).sum()))
        print(name, deltas[-2], deltas[-1])
    for name, rows in (("settings", settings), ("deltas", deltas), ("paired", paired)):
        write(directory / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
