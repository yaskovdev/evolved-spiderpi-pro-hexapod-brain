"""Exp391. Change the start, not the furniture or the watch. Simulate the first view too."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from robot import late_trial, leg_trial, watch_trial

DISCS = ("a1", "b6")
CELLS = tuple(product(DISCS, (720, 800, 880, 960), (620, 690, 760, 830), (-45, -15, 15, 45)))
REPEATS = 4
FIRST = 3910000
SEEDS = range(FIRST, FIRST + REPEATS * len(CELLS))
PILOT = (3919000, 3919051, 3919127, 3919128, 3919252, 3919255)
WATCHES = ("pilot", "short", "patch")
ARMS = late_trial.ARMS
CONDITION = "view-current-ordinary"


def cell(seed):
    if seed in PILOT:
        return (seed - PILOT[0]) // 2
    if seed not in SEEDS:
        raise ValueError("not a grid seed")
    return (seed - FIRST) // REPEATS


@lru_cache(maxsize=2)
def reference(directory, walk):
    from robot import paired_report

    _, disc, scale = paired_report.track(directory / walk)
    return disc, scale


def inputs(directory, seed, *, index=None):
    walk, x, y, yaw = CELLS[cell(seed) if index is None else index]
    disc, scale = reference(directory, walk)
    u, v, angle = np.random.default_rng([seed, 391]).uniform([-10., -10., -3.], [10., 10., 3.])
    dx, dy = disc - np.array([x + u, y + v]) * [scale, -scale]
    start = dict(walk=walk, dx=dx, dy=dy, heading=math.degrees(math.atan2(dy, dx)) + yaw + angle)
    return start, disc, scale, None, None


def scene(start, disc, scale, seed, watch, condition):
    from robot import apartment

    if watch == "short":
        room = apartment.ShortClaw(start, disc, scale, seed, "pilot", condition)
        room.layout = watch
        return room
    return apartment.Apartment(start, disc, scale, seed, watch, condition)


def run(job):
    return watch_trial.run(job, cells=[("current", w) for w in WATCHES], room_type=scene, sample=inputs, arms=ARMS)


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    jobs = ((directory, out, seed) for seed in (PILOT if pilot else SEEDS))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(pool.map(run, jobs), 1):
            rows.extend(group)
            if i % 32 == 0:
                print(i, "starts,", len(rows), "motions", flush=True)
    write(out / "returns.tsv", rows)
    print(len(rows), "motions saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
