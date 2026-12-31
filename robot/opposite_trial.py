"""Exp403. Move the extra Scatter posts, not the robot, target, masks or sector noise."""
import argparse
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from robot import clutter_trial, leg_trial, rank_trial

BARE = {"side": "scatter", "cross": "noise"}


def triples():
    for condition, layout, seed in clutter_trial.keys():
        facing, variant = layout.split("-")
        if variant in BARE:
            yield tuple((condition, facing + "-" + v, seed) for v in (BARE[variant], variant, "other-" + variant))


@lru_cache(maxsize=64)
def reflected(seed, layout):
    facing, marker, variant = layout.split("-")
    if marker != "other" or variant not in BARE:
        raise ValueError("need an occupied training flank")
    start, posts, mask, ghost = clutter_trial.draw(seed, facing + "-" + variant)
    n = len(rank_trial.draw(seed, facing + "-scatter")[1])
    sites = posts[:n] + tuple((x, -y) for x, y in posts[n:])
    xy = np.asarray(sites)
    i, j = np.triu_indices(len(xy), 1)
    return (start, sites, mask, ghost), np.linalg.norm(xy[i] - xy[j], axis=1).min()


def draw(seed, layout):
    room, gap = reflected(seed, layout)
    if gap < .14:
        raise ValueError("reflected posts too close")
    return room


def manifest():
    for bare, occupied, (condition, layout, seed) in triples():
        (_, posts, _, _), gap = reflected(seed, layout)
        yield dict(condition=condition, layout=layout, seed=seed, bare=bare[1], occupied=occupied[1],
                   moved=len(posts) - rank_trial.design(seed)[2], min_gap=gap, include=int(gap >= .14))


def keys():
    for r in manifest():
        if r["include"]:
            yield r["condition"], r["layout"], r["seed"]


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    write(out / "reflections.tsv", list(manifest()))
    clutter_trial.batches(directory, out, workers, list(keys()), execute=partial(clutter_trial.run, sample=draw),
                          sample=draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("out", type=Path, help="exp403/train")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
