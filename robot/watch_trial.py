"""Exp368. Same first observation and six-legged return under two independent exit watches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from robot import apartment_trial, delivery_trial, frozen_sweep_trial, late_command, leg_trial, mirror_trial
from robot import transport_trial

SECONDS = 23
ARMS = ("still", "stock", "slow", "region", "wait", "joint", "spinhold")
CLOCKS = {"earlier": "now", "current": "usual"}
WATCHES = apartment_trial.LAYOUTS
SEEDS = range(apartment_trial.FIRST, apartment_trial.FIRST + 12 * apartment_trial.REPEATS)
PILOT = (314000, 314005, 314007, 314019, 314040)


def inputs(directory, seed):
    from robot import apartment, paired_report

    start = leg_trial.starts(directory)[(seed - apartment_trial.FIRST) % 12]
    folder = directory / start["walk"]
    first = apartment.first_view(folder)
    raw = paired_report.events(folder / "ranges.jsonl")[0]["found"] is not None
    _, disc, scale = paired_report.track(folder)
    return start, disc, scale, first, raw


def run(job, *, cells=tuple(product(CLOCKS, WATCHES)), room_type=None, sample=inputs, arms=ARMS, scans=None,
        limit=SECONDS + 1, search_limit=None, dispatch_type=late_command.Dispatch, observe=None):
    directory, out, seed = job
    make = leg_trial.controller(directory)
    from robot import apartment, slide_body

    start, disc, scale, first, raw = sample(directory, seed)
    if observe is not None and (len(cells) != 1 or len(arms) != 1):
        raise ValueError("a poll observer belongs to just one walk")
    if search_limit is not None and (first is not None or not 0 < search_limit < limit):
        raise ValueError("expected a search cutoff before the deadline on a simulated first view")
    seconds = limit - int(first is not None)
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=limit)

    def scene(key):
        return (room_type or apartment.Apartment)(start, disc, scale, seed, key[1], "ordinary")

    rows = []
    for clock, watch in cells:
        key = f"view-{clock}-ordinary", watch, seed
        data = {}
        for arm in arms:
            dispatch = dispatch_type(CLOCKS[clock])
            buffer = delivery_trial.Last() if clock == "current" and arm in ARMS[3:] else None
            row, tr = frozen_sweep_trial.motion(
                make, key, ages if clock == "current" else 0, arm, None, make_scene=scene,
                body_type=slide_body.Body, seconds=search_limit if arm == "still" and search_limit else seconds,
                buffer=buffer, dispatch=dispatch, first=first, raw=raw, search_limit=search_limit,
                scan=None if scans is None else scans[watch, arm], observe=observe)
            row.update(walk=start["walk"], event=dispatch.event, pending=int(dispatch.rest and row["stop"] != "rest"))
            tr.update(queue=np.asarray(dispatch.log).reshape(-1, 6), yaw=np.asarray(dispatch.yaw))
            if hasattr(dispatch, "feedback"):
                tr["feedback"] = np.asarray(dispatch.feedback).reshape(-1, 2)
            if buffer is not None:
                tr["delivered"] = np.asarray(buffer.delivered).reshape(-1, 4)
            data.update({f"{arm}_{k}": v for k, v in tr.items()})
            rows.append(row)
        save = np.savez_compressed if scans is None else np.savez
        save(out / mirror_trial.filename(key), **data)
    return rows


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    jobs = ((directory, out, seed) for seed in (PILOT if pilot else SEEDS))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, group in enumerate(pool.map(run, jobs), 1):
            rows.extend(group)
            if i % 12 == 0:
                print(i, "starts,", len(rows), "motions", flush=True)
    write(out / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp344 and exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
