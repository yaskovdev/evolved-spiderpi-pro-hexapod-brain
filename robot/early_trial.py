"""Exp359. Execute early alternatives in the two Pinch rooms, preserving the first 40 s of noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import frozen_sweep_trial as prior, leg_trial, mirror_trial, transport_trial

SECONDS = 64
CONDITION = "view-mid-both"


def keys():
    for seed in range(prior.FIRST, prior.FIRST + prior.COUNT):
        if prior.layout(seed, False).endswith("-pinch"):
            for shift in (False, True):
                yield CONDITION, prior.layout(seed, shift), seed


def scene(key):
    return extend(prior.scene(key))


def extend(room, seconds=SECONDS):
    # The trial has permanent masks, even past the 60 s limit of the original flat world.
    room.hidden = np.repeat(room.hidden[:1], seconds, axis=0)
    room.ghost = np.repeat(room.ghost[:1], seconds, axis=0)
    return room


def run(job, *, make_scene=scene, reference="exp356", alternatives=True, paths=None, seconds=SECONDS):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import early_routes, region_report, return_walk

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=seconds)
    name = mirror_trial.filename(key)
    rows, data = {}, {}
    departure = None
    if paths is None:
        paths = early_routes.PATHS
    for arm in (*prior.CONTROLS, *(paths if alternatives else ())):
        fixed = arm in early_routes.PATHS
        if fixed and departure is None:
            break
        scan = early_routes.Fixed(return_walk.SPEEDS, arm) if fixed else None
        parent = "spinhold" if fixed else arm
        row, trace = prior.motion(make, key, delays, parent, None, make_scene=make_scene, seconds=seconds, scan=scan)
        row["arm"] = arm
        if fixed:
            ref = rows["spinhold"]
            if (row["bend"] != early_routes.PATHS[arm][0] or row["goal"] != ref["goal"]
                    or row["mark_tick"] != ref["mark_tick"]):
                raise ValueError(f"different departure: {key} {arm}")
            if leg_trial.match(original, trace) < departure:
                raise ValueError("command changed before the choice")
        if arm == "spinhold" and row["bend"] is not None:
            original = trace
            departure = np.flatnonzero(trace["action"][:, 3])[-1] + 1
        rows[arm] = row
        data.update({f"{arm}_{k}": v for k, v in trace.items()})
    if reference is not None:
        with np.load(directory.parent / reference / name) as old:
            for arm in prior.CONTROLS:
                region_report.reference(data, old, arm)
    np.savez_compressed(out / name, **data)
    return list(rows.values())


def main(directory, out, workers, *, schedule=keys, execute=run):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(exist_ok=True, parents=True)
    jobs = [(directory, out, k) for k in schedule()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(execute, jobs), 1):
            rows.extend(batch)
            if i % 32 == 0 or i == len(jobs):
                write(out / "returns.tsv", rows)
                print(i, "starts,", len(rows), "motions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347 and the exp356 physics traces")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
