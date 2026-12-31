"""Exp380. Change yaw during a detour, retaining the same scan, route and decision clock."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, transport_trial

PILOT = 32


def keys(pilot):
    for key in rank_trial.keys("train"):
        if not pilot or key[2] < rank_trial.TRAIN + PILOT:
            yield key


def schedule(train, pilot):
    from robot import speed_loop_report

    rows = speed_loop_report.indexed(train / "returns.tsv")
    for key in keys(pilot):
        if pilot or float(rows[*key, "spinhold"]["bend"] or 0.):
            yield key


def run(job, *, pilot):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import return_walk, speed_loop_trial, waypoint_heading

    name = mirror_trial.filename(key)
    with np.load(directory.parent / "exp360/train" / name) as old:
        ref = speed_loop_trial.trace(old, "spinhold")
        if pilot:
            original = {k.removeprefix("spinhold_"): old[k] for k in old.files if k.startswith("spinhold_")}
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=early_trial.SECONDS)
    rows, arrays = [], {}
    arms = waypoint_heading.ARMS
    for arm in (("spinhold", *arms) if pilot else arms):
        scan = None if arm == "spinhold" else waypoint_heading.Scan(return_walk.SPEEDS, arm)
        row, track = early_trial.prior.motion(make, key, delays, "spinhold", None, make_scene=rank_trial.scene,
                                              seconds=early_trial.SECONDS, scan=scan)
        if pilot and (arm == "spinhold" or not row["bend"]):
            if track.keys() != original.keys():
                raise ValueError("changed control fields")
            for k in track:
                np.testing.assert_array_equal(track[k], original[k], err_msg=f"{key} {arm} {k}")
            continue
        if not row["bend"] or leg_trial.match(ref, track) <= np.flatnonzero(ref["action"][:, 3])[-1]:
            raise ValueError("not the same departure")
        row["arm"] = arm
        rows.append(row)
        arrays.update({f"{arm}_{k}": v for k, v in track.items()})
    if arrays:
        np.savez_compressed(out / name, **arrays)
    return rows


def main(directory, out, workers, pilot):
    out.mkdir(parents=True, exist_ok=False)
    train = directory.parent / "exp360/train"
    early_trial.main(directory, out, workers, schedule=partial(schedule, train, pilot),
                     execute=partial(run, pilot=pilot))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347 and exp360/train")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
