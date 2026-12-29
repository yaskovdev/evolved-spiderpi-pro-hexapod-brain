"""Exp273 paired lives and, with --attempts, the open-floor returns and last sighting in each local approach."""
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


def attempts(directory):
    from spider import mat_return

    with (directory / "attempts.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    summary = []
    for error in (0., 0.5, 1., 1.5):
        for arm in mat_return.ARMS:
            group = [r for r in rows if r["arm"] == arm and float(r["error"]) == error]
            if [int(r["seed"]) for r in group] != list(mat_return.SEEDS):
                raise ValueError(f"unpaired returns: {error}, {arm}")
            seen = [r for r in group if r["first"]]
            row = dict(error=error, arm=arm, starts=len(group), seen=len(seen),
                       energy=np.mean([float(r["energy"]) for r in group]))
            for prefix, sample in (("", group), ("seen_", seen)):
                row[prefix + "lay"] = sum(bool(r["lay"]) for r in sample)
                for key in ("reached", "pad15", "pad3", "charged"):
                    row[prefix + key] = sum(int(r[key]) for r in sample)
            summary.append(row)
    write(directory / "returns.tsv", summary)

    # A hit while walking is not a landing. Stop at the first lie command, before the tracker clears.
    with np.load(directory / "local.npz") as track:
        pos, target = track["pos"], track["target"]
        seen, use, asleep = track["seen"], track["use"], track["asleep"]
    gap = np.linalg.norm(pos - [3., 0.], axis=2)
    error = np.linalg.norm(target - [3., 0.], axis=2)
    outcomes = []
    for i, seed in enumerate(mat_return.SEEDS):
        looks, down = np.flatnonzero(seen[:, i]), np.flatnonzero(asleep[:, i])
        last = int(looks[-1]) if len(looks) else None
        stop = int(down[0]) if len(down) else len(pos) - 1
        live = use[stop, i]
        outcomes.append(dict(seed=seed, last=last, stop=stop, lay=int(down.size > 0),
                             last_gap=None if last is None else gap[last, i],
                             last_error=None if last is None else error[last, i],
                             min_gap=gap[:stop + 1, i].min(), stop_gap=gap[stop, i],
                             expired=int(last is not None and not live),
                             min_tracked=None if last is None else gap[last:, i][use[last:, i]].min(),
                             stop_error=error[stop, i] if live else None))
    write(directory / "last.tsv", outcomes)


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
    columns["net"] = columns["taken"] - columns["spent"]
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
                                 net=arm["net"][j].mean(), taken=arm["taken"][j].mean(), spent=arm["spent"][j].mean(),
                                 deaths=arm["died"][j].sum(), still=-start.mean(), lie=-lie.mean(),
                                 lie_deaths=(lie == start).sum(), **{k: int(arm[k][j].sum())
                                 for k in ("looks", "unmatched", "steered", "meals")}))
            for i, seed in enumerate(SEEDS):
                paired.append(dict(flat=flat, world=world, arm=name, seed=seed, energy=arm["fitness"][j, i],
                                   change=arm["fitness"][j, i] - base["fitness"][j, i],
                                   died=arm["died"][j, i], base_died=base["died"][j, i]))
        for key in ("fitness", "net", "meals", "died"):
            diff = arm[key] - base[key]
            lo, hi = np.percentile(diff.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5])
            deltas.append(dict(arm=name, metric=key, mean=arm[key].mean(), change=diff.mean(), lo=lo, hi=hi,
                               higher=(diff > 0).sum(), lower=(diff < 0).sum(), tied=(diff == 0).sum()))
            print(name, key, f"{diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]")
    for name, rows in (("settings", settings), ("deltas", deltas), ("paired", paired)):
        write(directory / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--attempts", action="store_true", help="report single returns instead of whole lives")
    args = parser.parse_args()
    if args.attempts:
        attempts(args.directory)
    else:
        report(args.directory)
