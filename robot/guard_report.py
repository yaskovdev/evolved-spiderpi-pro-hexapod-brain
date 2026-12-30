"""Exp280: require complete pairs. Resample seed numbers jointly over layouts or flat settings."""
import argparse
import csv
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return

ARMS = guard_return.ARMS
FIRST = 2800
BATCH = 16
FLATS = (3, 8)
WORLDS = ("nominal", "robust")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def paired(groups, keys):
    """A seed's two layouts or four lives contribute one paired difference to each draw."""
    n = groups["plain"][keys[0]].shape[1]
    draws = np.random.default_rng(280).integers(n, size=(10000, n))
    for arm in ("echo", "full"):
        for k in keys:
            diff = groups[arm][k] - groups["plain"][k]
            lo, hi = np.percentile(diff.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5])
            yield dict(arm=arm, metric=k, mean=diff.mean(), lo=lo, hi=hi, higher=int((diff > 0).sum()),
                       lower=int((diff < 0).sum()), tied=int((diff == 0).sum()))


def approaches(directory):
    rows = read(directory / "returns.tsv")
    summary, groups = [], {}
    keys = ("touch", "near_touch", "push", "near_push", "blows", "belly", "clean", "pad15", "energy", "changed")
    for arm in ARMS:
        parts = []
        for layout in guard_return.LAYOUTS:
            sample = [r for r in rows if r["layout"] == layout and r["arm"] == arm]
            if [int(r["seed"]) for r in sample] != list(guard_return.SEEDS):
                raise ValueError(f"unpaired {layout} {arm}")
            data = {k: np.array([float(r[k]) for r in sample]) for k in (*keys, "post_y", "memory_x", "memory_y")}
            parts.append(data)
            if arm != "plain":
                for k in ("post_y", "memory_x", "memory_y"):
                    np.testing.assert_array_equal(data[k], groups["plain"][k][len(parts) - 1])
            summary.append(dict(layout=layout, arm=arm, n=len(sample), lay=sum(bool(r["lay"]) for r in sample),
                                **{k: v.mean() if k in ("energy", "changed", "push", "near_push") else int(v.sum())
                                   for k, v in data.items() if k in keys}))
        groups[arm] = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
    write(directory / "layouts.tsv", summary)
    posts = {a: {k: v[1:] for k, v in d.items()} for a, d in groups.items()}
    write(directory / "post-deltas.tsv", list(paired(posts, keys)))
    for a in ARMS:
        sample = posts[a]
        print(a, *(f"{k} {sample[k].mean():.4f}" for k in keys))
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def net_energy(data):
    """Charge spent in the last tick can exceed what remained in a depleted battery."""
    score = forage2d.energy_of(data["offspring"], data["end"], data["start"], data["contact_awake"],
                               data["hits"], 0.01, 1., 600.)
    np.testing.assert_allclose(data["fitness"], score, atol=1e-5)
    return data["offspring"] + data["end"] - data["start"]


def lives(directory):
    summary, groups = [], {}
    keys = ("fitness", "net", "died", "blows", "contact_awake", "meals")
    for arm in ARMS:
        parts = []
        for flat in FLATS:
            rows = [r for start in (FIRST, FIRST + BATCH)
                    for r in read(directory / f"{arm}-{flat}-{start}.tsv")]
            for world in WORLDS:
                sample = [r for r in rows if r["world"] == world]
                seeds = range(2000000 + FIRST, 2000000 + FIRST + 2 * BATCH)
                if [int(r["seed"]) for r in sample] != list(seeds):
                    raise ValueError(f"unpaired {arm} {flat} {world}")
                data = {k: np.array([float(r[k]) for r in sample]) for k in sample[0] if k not in ("world", "seed")}
                data["died"] = (data["end"] <= 0.).astype(int)
                data["net"] = net_energy(data)
                parts.append(data)
                start = data["start"]
                if arm != "plain":
                    np.testing.assert_array_equal(start, groups["plain"]["start"][len(parts) - 1])
                lie = np.minimum(start, forage2d.LYING_DRAIN * 1800 / 600)
                summary.append(dict(flat=flat, world=world, arm=arm, n=len(sample), still=-start.mean(),
                                    lie=-lie.mean(), lie_deaths=int((lie == start).sum()),
                                    **{k: int(data[k].sum()) if k in ("blows", "died", "meals") else data[k].mean()
                                       for k in keys}))
        groups[arm] = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
        print(arm, *(f"{k} {groups[arm][k].mean():.4f}" for k in keys))
    write(directory / "settings.tsv", summary)
    write(directory / "life-deltas.tsv", list(paired(groups, keys)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lives", action="store_true")
    args = parser.parse_args()
    (lives if args.lives else approaches)(args.directory)
