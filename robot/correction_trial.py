"""Exp318. Same observations up to the first action change. Never replay past that change.

    NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -m robot.correction_trial runs/exp297 runs/exp318 --workers 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import apartment_trial, leg_trial, region_trial

CONTROLS = ("still", "stock", "slow", "region")
GROUPS = (*((c, "patch") for c in apartment_trial.CONDITIONS), *region_trial.GROUPS,
          ("ordinary", "slot"), ("silent", "slot"))


def setup(directory, start, seed, condition, layout):
    make = leg_trial.controller(directory)
    from robot import apartment, paired_report, return_body

    folder = directory / start["walk"]
    if layout == "patch":
        first = apartment.first_view(folder)
        _, disc, scale = paired_report.track(folder)
        return make, first, 23, partial(apartment.Apartment, start, disc, scale, seed, layout, condition)
    return make, None, region_trial.SECONDS, partial(return_body.Room, start, seed, layout, condition)


def run(job):
    directory, out, start, seed, condition, layout = job
    make, first, seconds, room = setup(directory, start, seed, condition, layout)
    from robot import path_correction, return_walk

    rows, tracks = [], {}
    for arm in (*CONTROLS, *path_correction.ARMS):
        rule = None
        if arm == "region" or arm in path_correction.ARMS:
            rule = path_correction.Correction(arm, return_walk.SPEEDS)
        row, track = return_walk.run(make, room(), start["walk"], arm, seconds,
                                     first=first, correction=rule)
        row.setdefault("goal", None)
        log = np.array(rule.log if rule is not None else []).reshape(-1, 8)
        track["correction"] = log
        touched = np.flatnonzero(track["touch"])
        confirmed = track["decision"][np.isfinite(track["decision"][:, 11]), 0]
        unconfirmed = bool(len(touched) and (not len(confirmed) or touched[0] < 20 * confirmed[0]))
        row.update(changes=int(log[:, 7].sum()), stops=int(log[:, 4].sum()), rotations=int((log[:, 3] != 0.).sum()),
                   past=int((log[:, 6] > 0.).sum()), first_unconfirmed=int(unconfirmed))
        if arm == "still" and (row["touch"] or row["hit"]):
            raise ValueError(f"invalid stationary control {seed} {layout}")
        rows.append(row)
        tracks[arm] = track
    for a, b in combinations(tuple(tracks)[1:], 2):
        leg_trial.match(tracks[a], tracks[b])
    for arm in path_correction.ARMS:
        log = tracks[arm]["correction"]
        changed = np.flatnonzero(log[:, -1])
        n = int(changed[0]) + 1 if len(changed) else len(log)
        # The first decision can be at tick 0 or 25. A near stop can suppress a proposed command.
        proposed = tracks["region"]["correction"][:, :3]
        np.testing.assert_array_equal(log[:n, :3], proposed[:n])
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return rows


def main(directory, out, workers, trial=run):
    leg_trial.controller(directory)
    from robot import return_body
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    starts = leg_trial.starts(directory) * len(return_body.OFFSETS)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout in GROUPS:
            first = apartment_trial.FIRST if layout == "patch" else return_body.REVERSED
            jobs = [(directory, out, start, first + i, condition, layout) for i, start in enumerate(starts)]
            for batch in pool.map(trial, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, layout, len(rows), "returns", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
