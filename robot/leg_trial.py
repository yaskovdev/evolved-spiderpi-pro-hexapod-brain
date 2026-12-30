"""Exp308. Run the paired short returns and keep the joint traces.

    NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -m robot.leg_trial runs/exp297 runs/exp308 --workers 4
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from robot import belief_trial

LAYOUTS = ("clear", "chair", "wall")
CONDITIONS = ("ordinary", "silent", "fixed")
ARMS = ("stock", "slow", "centre", "sweep", "decline")


def starts(directory):
    with (directory / "approaches.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 12 or len({r["walk"] for r in rows}) != 12:
        raise ValueError("expected twelve different exp297 starts")
    return rows


def arms(condition):
    return {"ordinary": (*ARMS, "still"), "silent": ARMS, "fixed": ("stock", "sweep")}[condition]


def groups():
    for condition in CONDITIONS:
        for layout in LAYOUTS:
            if (condition, layout) != ("silent", "clear"):
                yield condition, layout


@lru_cache(maxsize=1)
def controller(directory):
    # Set SPIDER_* before the child imports the sensor and map modules.
    return belief_trial.stock(directory)


def match(a, b):
    """Same observations through the first different decision, including the intervening 5 Hz ticks."""
    from robot.echo_clock import EVERY

    count = min(len(a["action"]), len(b["action"]))
    different = np.flatnonzero((a["action"][:count, :3] != b["action"][:count, :3]).any(axis=1))
    end = different[0] if len(different) else count
    np.testing.assert_array_equal(a["q"][:end + 1], b["q"][:end + 1])
    n = min(len(a["signal"]), len(b["signal"]), end // EVERY + 1)
    np.testing.assert_array_equal(a["signal"][:n], b["signal"][:n])
    # The final column is the policy's request to rest, not an input to it.
    n = min(np.searchsorted(track["decision"][:, 0], end, side="right") for track in (a, b))
    np.testing.assert_array_equal(a["decision"][:n, :-1], b["decision"][:n, :-1])
    return end


def run(job):
    directory, out, start, seed, layout, condition = job
    make = controller(directory)
    from robot import return_walk as trial

    rows, tracks = {}, {}
    for arm in arms(condition):
        row, trace = trial.approach(make, start, seed, layout, condition, arm)
        rows[arm], tracks[arm] = row, trace
        if arm not in ("stock", "still"):
            match(tracks["stock"], trace)
        if arm == "sweep" and "centre" in tracks:
            end = match(tracks["centre"], trace)
            if rows["centre"]["scan_s"] != row["scan_s"] or np.any(trace["action"][end:, 3]):
                raise ValueError("the centre and sweep histories diverged before completing the look")
        if arm == "decline":
            end = match(tracks["sweep"], trace)
            if end != len(trace["action"]):
                raise ValueError("the veto changed an earlier command")
            if row["stop"] != "decline":
                np.testing.assert_array_equal(tracks["sweep"]["q"], trace["q"])
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, trace in tracks.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers):
    controller(directory)
    from robot import return_body, return_walk
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    initial = starts(directory)
    replays = [return_walk.replay(directory / row["walk"], row, return_body.FIRST + i)
               for i, row in enumerate(initial)]
    write(out / "replay.tsv", replays)
    valid = [r for r in replays if r["error_cm"] is not None]
    print(len(valid), "real pairs, median errors and standing displacement",
          {k: np.median([r[k] for r in valid]) for k in ("error_cm", "error_deg", "observed_cm")}, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout in groups():
            jobs = [(directory, out, row, return_body.FIRST + i, layout, condition)
                    for i, row in enumerate(initial * len(return_body.OFFSETS))]
            for batch in pool.map(run, jobs):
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
