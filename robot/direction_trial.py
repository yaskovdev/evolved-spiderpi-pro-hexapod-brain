"""Exp393. Hold a floor or a body direction between decisions, with two actual stops."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from robot import delivery_trial, enclosure_trial, floor_direction, frozen_sweep_trial, late_command, late_trial
from robot import leg_trial, mirror_trial, transport_trial

FIRST, COUNT = 3930000, 128
MODES, DEADLINES = ("ordinary", "both"), (24, 40)
ARMS = (*late_trial.ARMS, *floor_direction.METHODS)
PILOT = ((58, "both", "large"), (1, "both", "near"), (6, "both", "near"),
         (43, "ordinary", "large"), (42, "ordinary", "near"))


def layout(seed, room):
    ref = late_trial.FIRST + seed - FIRST if FIRST <= seed < FIRST + COUNT else seed
    return late_trial.layout(ref, room)


def keys(pilot):
    if pilot:
        for i, mode, room in PILOT:
            seed = late_trial.FIRST + i
            yield f"view-mid-{mode}", layout(seed, room), seed
    else:
        for seed, mode, room in product(range(FIRST, FIRST + COUNT), MODES, late_trial.ROOMS):
            yield f"view-mid-{mode}", layout(seed, room), seed


def draw(seed, name):
    if name != layout(seed, name.split("-")[2]):
        raise ValueError(name)
    return enclosure_trial.placement(seed, name)


def scene(key):
    return enclosure_trial.scene(key, sample=draw)


def parent(arm):
    return "spinhold" if arm in floor_direction.METHODS else arm


def walk(make, key, delays, seconds, arm):
    from robot import return_walk

    dispatch = (floor_direction.Dispatch(arm, return_walk.SPEEDS) if arm in floor_direction.METHODS
                else late_command.Dispatch("usual"))
    buffer = delivery_trial.Last() if parent(arm) in delivery_trial.ROUTES else None
    row, tr = frozen_sweep_trial.motion(make, key, delays, parent(arm), None, make_scene=scene,
                                       body_type=enclosure_trial.sounder, seconds=seconds, buffer=buffer,
                                       dispatch=dispatch)
    if buffer is not None:
        tr["delivered"] = np.asarray(buffer.delivered).reshape(-1, 4)
    tr.update(queue=np.asarray(dispatch.log).reshape(-1, 6), yaw=np.asarray(dispatch.yaw))
    row.update(arm=arm, event=None, pending=int(dispatch.rest and row["stop"] != "rest"))
    return row, tr


def run(job, *, arms=ARMS, walk=walk):
    directory, out, key = job
    make = leg_trial.controller(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    rows = {}
    for seconds in DEADLINES:
        rows[seconds], data = [], {}
        for arm in arms:
            row, track = walk(make, key, delays, seconds, arm)
            rows[seconds].append(row)
            data.update({f"{arm}_{k}": v for k, v in track.items() if k != "height_mm"})
        np.savez_compressed(out / str(seconds) / mirror_trial.filename(key), **data)
    return rows


def main(directory, out, workers, pilot, *, schedule=keys, execute=run):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    rows = {s: [] for s in DEADLINES}
    for s in rows:
        (out / str(s)).mkdir()
    jobs = ((directory, out, k) for k in schedule(pilot))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(execute, jobs), 1):
            for s in rows:
                rows[s].extend(batch[s])
            if i % 32 == 0:
                print(i, "starts,", sum(map(len, rows.values())), "motions", flush=True)
    for s in rows:
        write(out / str(s) / "returns.tsv", rows[s])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp367 for the pilot check")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
