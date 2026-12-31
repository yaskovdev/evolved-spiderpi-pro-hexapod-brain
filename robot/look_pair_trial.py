"""Exp395. Compare two predictions for a look without giving the camera law to the search."""
import argparse
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from robot import delivery_trial, direction_trial, enclosure_trial, frozen_sweep_trial, late_command, late_trial

FIRST, COUNT = 3950000, 128
MODES, DEADLINES = direction_trial.MODES, direction_trial.DEADLINES
CAMERAS = ("independent", "view", "scene")
EXTRA = ("fresh", "repeat")
ARMS = (*late_trial.ARMS, *EXTRA)
PILOT = ((3670058, "both"), (3670004, "ordinary"), (3670043, "ordinary"))


def layout(seed):
    old = late_trial.FIRST + seed - FIRST if FIRST <= seed < FIRST + COUNT else seed
    return late_trial.layout(old, "large")


def keys(pilot):
    starts = PILOT if pilot else product(range(FIRST, FIRST + COUNT), MODES)
    for seed, mode in starts:
        for camera in CAMERAS:
            yield f"{camera}-mid-{mode}", layout(seed), seed


def draw(seed, name):
    if name != layout(seed):
        raise ValueError("wrong layout")
    return enclosure_trial.placement(seed, name)


def scene(key):
    return enclosure_trial.scene(key, sample=draw)


def parent(arm):
    return "spinhold" if arm in EXTRA else arm


def motion(make, key, delays, seconds, arm):
    from robot import dependent_views, return_walk

    scan = dependent_views.Search(arm, return_walk.SPEEDS) if arm in EXTRA else None
    dispatch = late_command.Dispatch("usual")
    buffer = delivery_trial.Last() if parent(arm) in delivery_trial.ROUTES else None
    row, tr = frozen_sweep_trial.motion(make, key, delays, parent(arm), None, make_scene=scene,
                                       body_type=enclosure_trial.sounder, seconds=seconds, scan=scan, buffer=buffer,
                                       dispatch=dispatch, camera=key[0].split("-")[0])
    if buffer is not None:
        tr["delivered"] = np.asarray(buffer.delivered).reshape(-1, 4)
    tr.update(queue=np.asarray(dispatch.log).reshape(-1, 6), yaw=np.asarray(dispatch.yaw))
    row.update(arm=arm, event=None, pending=int(dispatch.rest and row["stop"] != "rest"))
    return row, tr


run = partial(direction_trial.run, arms=ARMS, walk=motion)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp367 for the pilot")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    direction_trial.main(args.directory, args.out, args.workers, args.pilot, schedule=keys, execute=run)
