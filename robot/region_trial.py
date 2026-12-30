"""Exp310. Paired six-leg walks to the centre, a short point or a set of places to rest.

    NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -m robot.region_trial runs/exp297 runs/exp310 --workers 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial

SECONDS = 40
ARMS = ("stock", "slow", "sweep", "short", "region", "still")
GROUPS = tuple((c, k) for c, k in leg_trial.groups() if c != "fixed")


def compare(rows, traces, arm):
    """The new destination must not change the look, or any decision without a centre conflict."""
    ref, alt = rows["sweep"], rows[arm]
    a, b = traces["sweep"], traces[arm]
    end = leg_trial.match(a, b)
    for key in ("scan_s", "used", "gap", "intrusion_cm"):
        if ref[key] != alt[key]:
            raise ValueError(f"{arm} changed the scan: {key}")
    if np.any(b["action"][end:, 3]) or np.any(a["action"][end:, 3]):
        raise ValueError(f"{arm} changed a command before the end of the look")
    if alt["goal"]:
        if ref["intrusion_cm"] <= 2. or (arm == "short" and alt["goal"] != 1):
            raise ValueError("shifted the goal without a qualifying conflict")
    else:
        if alt["stop"] != ref["stop"]:
            raise ValueError("changed the stop despite the same goal")
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    if end < max(len(a["action"]), len(b["action"])) or ref["stop"] != alt["stop"]:
        return end
    return None


def run(job):
    directory, out, start, seed, layout, condition = job
    make = leg_trial.controller(directory)
    from robot import return_walk

    rows, traces = {}, {}
    for arm in ARMS:
        row, trace = return_walk.approach(make, start, seed, layout, condition, arm, seconds=SECONDS)
        rows[arm], traces[arm] = row, trace
        if arm not in ("stock", "still"):
            leg_trial.match(traces["stock"], trace)
        row["changed_tick"] = compare(rows, traces, arm) if arm in ("short", "region") else None
    if rows["region"]["goal"] == rows["short"]["goal"]:
        for key in traces["region"]:
            np.testing.assert_array_equal(traces["region"][key], traces["short"][key], err_msg=key)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, trace in traces.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import return_body
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    initial = leg_trial.starts(directory) * len(return_body.OFFSETS)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for first in (return_body.FIRST, return_body.REVERSED):
            for condition, layout in GROUPS:
                jobs = [(directory, out, start, first + i, layout, condition) for i, start in enumerate(initial)]
                for batch in pool.map(run, jobs):
                    rows.extend(batch)
                write(out / "returns.tsv", rows)
                print(first, condition, layout, len(rows), "returns", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
