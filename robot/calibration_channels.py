"""Exp453. Identify which fields changed in a full trace without retaining the large arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import approach_deadline, blank_turn_trial, leg_trial, view_route_trial, view_route_walk
from .calibration_film import fields


def stamp(values):
    x = values.copy()
    if np.issubdtype(x.dtype, np.floating):
        x[x == 0.] = 0.
        x[np.isnan(x)] = np.nan
    return blank_turn_trial.digest({"field": x})


def replay(job):
    directory, r = job
    room, arm = r["room"], r["arm"]
    key = view_route_trial.early_trial.CONDITION, r["layout"], int(r["seed"])
    if "schedule" in r:
        from robot import return_walk, view_route

        run, _ = view_route_walk.motion(directory, room, key)
        _, trace = run(search_move=view_route.Scan(return_walk.SPEEDS, r["schedule"], arm))
    else:
        _, trace, _ = approach_deadline.motion(directory, room, key, arm, approach_deadline.SHORT)
    if blank_turn_trial.digest(trace) != r["digest"]:
        raise ValueError(f"not the scored motion: {room} {key} {arm}")
    return dict(room=room, layout=key[1], seed=key[2], schedule=r.get("schedule", ""), arm=arm, digest=r["digest"],
                **{k: stamp(x) for k, x in fields(trace).items()})


def main(directory, tables, out, workers):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    if out.exists():
        raise ValueError("use a fresh comparison file")
    jobs = [(directory, r) for table in tables for r in guard_report.read(table)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(replay, jobs):
            rows.append(result)
            if len(rows) % 128 == 0 or len(rows) == len(jobs):
                print(len(rows), "of", len(jobs), "full traces reproduced", flush=True)
    write(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("tables", nargs="+", type=Path, help="controls.tsv or returns.tsv")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.tables, args.out, args.workers)
