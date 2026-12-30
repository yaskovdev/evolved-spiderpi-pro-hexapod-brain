"""Exp321. Same controllers and noise, different disc-floor physics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import bend_trial, correction_trial, forecast_trial, leg_trial

FLOORS = {"mu34": .34, "mu68": .68, "fixed": None}
ARMS = (*forecast_trial.CONTROLS, "simple", "history")


def batches(floors=FLOORS):
    for condition, layout, first, count in forecast_trial.batches():
        if condition == "ordinary" and layout != "clear":
            for floor in floors:
                yield floor, layout, first, count


def configure(room, floor):
    room.fixed = floor == "fixed"
    room.mat_friction = FLOORS[floor]
    return room


def run(job):
    directory, out, start, seed, floor, layout, weights = job
    make, first, seconds, room = correction_trial.setup(directory, start, seed, "ordinary", layout)
    from robot import return_walk, slide_body

    rows, tracks, widths = {}, {}, {"half": .5}
    for arm in ARMS:
        scene = configure(room(), floor)
        body = slide_body.Body(scene, seconds)
        scan = forecast_trial.route(arm, return_walk.SPEEDS, weights)
        row, track = return_walk.run(make, scene, start["walk"], arm, seconds, first=first, scan=scan, body=body)
        row.update(condition=floor, goal=scan.goal if row["bend"] is not None else None, selected=None)
        body.record(row, track)
        if arm not in forecast_trial.CONTROLS:
            row["selected"] = choice = "half" if scan.reduced else "region"
            widths[arm] = .5 if scan.reduced else 1.
            for key, value in tracks[choice].items():
                np.testing.assert_array_equal(track[key], value, err_msg=f"{arm}: {key}")
        if arm == "still" and (row["touch"] or row["hit"] or body.first_mat is not None):
            raise ValueError("bad standing control")
        rows[arm], tracks[arm] = row, track
    bend_trial.match(rows, tracks, widths)
    np.savez_compressed(out / f"{floor}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return list(rows.values())


def main(directory, prior, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    starts = leg_trial.starts(directory)
    with np.load(prior / "weights.npz") as z:
        weights = {"history": z["history"]}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for floor, layout, first, count in batches():
            jobs = [(directory, out, starts[i % len(starts)], first + i, floor, layout, weights) for i in range(count)]
            for batch in pool.map(run, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(floor, layout, len(rows), "walks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp320 frozen weights")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.out, args.workers)
