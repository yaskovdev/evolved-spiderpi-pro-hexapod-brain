"""Exp404. Move the second central post once, leaving both placements of the extra posts intact."""
import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np

from robot import clutter_trial, leg_trial, opposite_trial, rank_trial


def candidates():
    for condition, layout, seed in clutter_trial.keys("cross"):
        if layout.endswith(("-side", "-cross")) and rank_trial.design(seed)[2] >= 2:
            yield condition, layout, seed


def clearances(distance, posts):
    xy = np.asarray(posts)
    i, j = np.triu_indices(len(posts), 1)
    return (np.linalg.norm(xy, axis=1).min(), np.linalg.norm(xy - [distance, 0.], axis=1).min(),
            np.linalg.norm(xy[i] - xy[j], axis=1).min())


@lru_cache(maxsize=64)
def quartet(seed):
    variant = clutter_trial.variant(seed, "cross")
    _, away, count, _ = rank_trial.design(seed)
    if variant not in opposite_trial.BARE or count < 2:
        raise ValueError("need two central posts and occupied flanks")
    prefix = "away-" if away else "ahead-"
    layout = prefix + variant
    other = prefix + "other-" + variant
    start, posts, mask, ghost = clutter_trial.draw(seed, layout)
    reflected, _ = opposite_trial.reflected(seed, other)
    distance = start["dx"]
    x, y = posts[0]
    rng = np.random.default_rng([seed, 404])
    u = np.clip(x + distance * rng.uniform(-.20, .20), .24 * distance, .84 * distance)
    v = y - np.sign(y) * rng.uniform(.56, .90)
    rooms = {layout: posts, other: reflected[1]}
    for name, sites in tuple(rooms.items()):
        rooms[prefix + "lane-" + name[len(prefix):]] = (sites[0], (u, v), *sites[2:])
    gaps = {name: clearances(distance, sites) for name, sites in rooms.items()}
    include = all(a >= .38 and b >= .28 and c >= .14 for a, b, c in gaps.values())
    return start, rooms, mask, ghost, gaps, include


def manifest():
    for condition, _, seed in candidates():
        start, rooms, mask, ghost, gaps, include = quartet(seed)
        for layout, sites in rooms.items():
            a, b, c = gaps[layout]
            yield dict(condition=condition, seed=seed, layout=layout, distance=start["dx"],
                       posts=json.dumps(sites, separators=(",", ":")), mask="".join(map(str, mask.astype(int))),
                       ghost=int(ghost), start_gap=a, goal_gap=b, post_gap=c, include=int(include))


def keys(lane=True):
    for condition, _, seed in candidates():
        _, rooms, _, _, _, include = quartet(seed)
        if include:
            for layout in rooms:
                if ("-lane-" in layout) == lane:
                    yield condition, layout, seed


def draw(seed, layout):
    start, rooms, mask, ghost, _, include = quartet(seed)
    if not include or layout not in rooms or "-lane-" not in layout:
        raise ValueError("not an eligible Lane placement")
    return start, rooms[layout], mask, ghost


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    write(out / "placements.tsv", list(manifest()))
    schedule = list(keys())
    print(len(schedule) // 2, "eligible draws,", len(schedule), "new starts", flush=True)
    clutter_trial.batches(directory, out, workers, schedule, execute=partial(clutter_trial.run, sample=draw),
                          sample=draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("out", type=Path, help="exp404/train")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
