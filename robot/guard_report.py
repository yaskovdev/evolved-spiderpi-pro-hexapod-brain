"""Resample each seed jointly across layouts, settings and camera models."""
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


def paired(groups, keys, reference=None, *, arms=("echo", "full"), base="plain"):
    """A seed's two layouts or four lives contribute one paired difference to each draw."""
    n = groups["plain"][keys[0]].shape[1]
    draws = np.random.default_rng(280).integers(n, size=(10000, n))
    for arm in arms:
        for k in keys:
            diff = groups[arm][k] - groups[base][k]
            if reference is not None:
                diff = diff - (reference[arm][k] - reference[base][k])
            lo, hi = np.percentile(diff.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5])
            yield dict(arm=arm, metric=k, mean=diff.mean(), lo=lo, hi=hi, higher=int((diff > 0).sum()),
                       lower=int((diff < 0).sum()), tied=int((diff == 0).sum()))


def approaches(directory, arms=ARMS, seeds=guard_return.SEEDS):
    rows = read(directory / "returns.tsv")
    if len(rows) != len(arms) * len(seeds) * len(guard_return.LAYOUTS):
        raise ValueError("unexpected number of starts")
    summary, groups = [], {}
    keys = ("touch", "near_touch", "push", "near_push", "blows", "belly", "clean", "pad15", "energy", "changed")
    for arm in arms:
        parts = []
        for layout in guard_return.LAYOUTS:
            sample = [r for r in rows if r["layout"] == layout and r["arm"] == arm]
            if [int(r["seed"]) for r in sample] != list(seeds):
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
    posts = {a: {k: v[1:] for k, v in d.items()} for a, d in groups.items()}
    return summary, posts, keys


def memory_report(directory, selective=False, whole=False):
    if whole:
        arms = ("plain", "full", "narrow", "outside")
        summary, groups, keys = lives(directory, arms, first=2870)
    else:
        arms = guard_return.SELECTIVE_ARMS if selective else guard_return.MEMORY_ARMS
        seeds = guard_return.SELECTIVE_SEEDS if selective else guard_return.MEMORY_SEEDS
        summary, groups, keys = approaches(directory, arms, seeds)
    diffs = [dict(base=base, **row) for i, base in enumerate(arms[:-1])
             for row in paired(groups, keys, arms=arms[i + 1:], base=base)]
    write(directory / ("settings.tsv" if whole else "layouts.tsv"), summary)
    write(directory / ("life-deltas.tsv" if whole else "post-deltas.tsv"), diffs)
    for arm in arms:
        print(arm, *(f"{k} {groups[arm][k].mean():.4f}" for k in keys))
    if not whole:
        print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def net_energy(data):
    """Charge spent in the last tick can exceed what remained in a depleted battery."""
    score = forage2d.energy_of(data["offspring"], data["end"], data["start"], data["contact_awake"],
                               data["hits"], 0.01, 1., 600.)
    np.testing.assert_allclose(data["fitness"], score, atol=1e-5)
    return data["offspring"] + data["end"] - data["start"]


def lives(directory, arms=ARMS, first=FIRST):
    summary, groups = [], {}
    keys = ("fitness", "net", "died", "blows", "contact_awake", "meals")
    for arm in arms:
        parts = []
        for flat in FLATS:
            rows = [r for start in (first, first + BATCH)
                    for r in read(directory / f"{arm}-{flat}-{start}.tsv")]
            for world in WORLDS:
                sample = [r for r in rows if r["world"] == world]
                seeds = range(2000000 + first, 2000000 + first + 2 * BATCH)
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
    return summary, groups, keys


def report(directory, whole=False, legacy=None):
    load, table, prefix = (lives, "settings", "life") if whole else (approaches, "layouts", "post")
    summary, groups, keys = load(directory)
    if legacy is not None:
        _, reference, _ = load(legacy)
        for k in (("start",) if whole else ("post_y", "memory_x", "memory_y")):
            np.testing.assert_array_equal(groups["plain"][k], reference["plain"][k])
        write(directory / f"{prefix}-interactions.tsv", list(paired(groups, keys, reference)))
    write(directory / f"{table}.tsv", summary)
    write(directory / f"{prefix}-deltas.tsv", list(paired(groups, keys)))
    for arm in ARMS:
        print(arm, *(f"{k} {groups[arm][k].mean():.4f}" for k in keys))
    if not whole:
        print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def contacts(directory):
    """Only the single-post layouts: the room boundary is always beyond WALL_REACH."""
    rows = []
    for layout in ("way", "last"):
        with np.load(directory / f"{layout}-full.npz") as archive:
            track = dict(archive)
        for i in np.flatnonzero(track["push"].any(axis=0)):
            t = np.flatnonzero(track["push"][:, i])[0]
            delta = track["posts"][i, 0] - track["pos"][t, i]
            x, y = forage2d.turned(delta[None], -track["yaw"][t, i])[0]
            x -= forage2d.CAMERA_X
            bearing = abs(np.arctan2(y, x))
            half = np.arcsin(track["radii"][i, 0] / np.hypot(x, y))
            walls = track["walls"][:t + 1, i]
            detected = walls < forage2d.WALL_REACH
            close = walls < 0.9
            retained = close & (walls > forage2d.WALL_NEAR + 0.0005)

            def age(mask):
                times = np.flatnonzero(mask.any(axis=1))
                return t - times[-1] if len(times) else None

            rows.append(dict(seed=guard_return.SEEDS[i], layout=layout, time=t,
                             nearest_edge_deg=np.degrees(bearing - half), echo=track["echo"][t, i],
                             last_detection_s=age(detected), last_near_s=age(close), last_unclipped_s=age(retained),
                             forward=track["command"][t, i, 1], left=track["command"][t, i, 2]))
    write(directory / "first-contact.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    modes = parser.add_mutually_exclusive_group()
    parser.add_argument("--lives", action="store_true")
    modes.add_argument("--memory", action="store_true", help="compare all exp285 pairs on the same two post layouts")
    modes.add_argument("--selective", action="store_true", help="compare all exp287 pairs on the two post layouts")
    parser.add_argument("--legacy", type=Path, help="also compare the paired differences with this earlier run")
    parser.add_argument("--contacts", action="store_true", help="inspect full-check contacts from the saved tracks")
    args = parser.parse_args()
    if args.memory or args.selective:
        if args.legacy or args.contacts:
            parser.error("the exp283 camera comparisons use different seeds from the memory comparisons")
        if args.memory and args.lives:
            parser.error("no exp285 arm qualified for lives")
        memory_report(args.directory, args.selective, args.lives)
    else:
        report(args.directory, args.lives, args.legacy)
    if args.contacts:
        contacts(args.directory)
