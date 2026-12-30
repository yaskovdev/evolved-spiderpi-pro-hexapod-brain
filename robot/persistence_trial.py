"""Exp328. Matched six-leg searches, changing the raw detection process or the next turn."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_trial, forecast_trial, leg_trial, search_trial

SEARCH = ("wait", "spin", "search", "spinhold", "searchhold")
ARMS = (*search_trial.CONTROLS, *SEARCH)


def batches():
    from robot import return_body, view_persistence

    for model in view_persistence.MODELS:
        for facing in ("ordinary", "rotated"):
            for i in range(96):
                block, pose = divmod(i, 12)
                layout = return_body.TRANSFER[(block + pose) % 3]
                yield f"{model}-{facing}", layout, return_body.TEST_FIRST + i, 1
        yield f"{model}-ordinary", "patch", apartment_trial.FIRST, 48


def run(job):
    directory, out, start, seed, condition, layout = job
    leg_trial.controller(directory)
    from robot import return_walk, target_search, view_persistence

    model, facing = condition.split("-")
    rotation = search_trial.rotation(seed) if facing == "rotated" else 0
    if rotation:
        start = dict(start, heading=float(start["heading"]) + rotation)
    make, first, seconds, scene = correction_trial.setup(directory, start, seed, facing, layout)
    rows, tracks = {}, {}
    for arm in ARMS:
        room = scene()
        detector = room.mat_camera = view_persistence.Detector(seed, model)
        if arm in SEARCH:
            cls = view_persistence.Hold if arm in view_persistence.PARENTS else target_search.Scan
            scan = cls(arm, return_walk.SPEEDS)
        else:
            scan = forecast_trial.route(arm, return_walk.SPEEDS, {})
        row, track = return_walk.run(make, room, start["walk"], arm, seconds, first=first, scan=scan)
        trigger = scan.trigger if arm in SEARCH else None
        row.update(condition=condition, rotation=rotation, goal=scan.goal if row["bend"] is not None else None,
                   **search_trial.events(track, trigger))
        track["detection"] = np.asarray(detector.log).reshape(-1, 9)
        if arm in SEARCH:
            track["views"] = np.asarray(scan.views).reshape(-1, 10)
        rows[arm], tracks[arm] = row, track
    search_trial.compare(tracks, rows, SEARCH)
    if rows["still"]["touch"] or rows["still"]["loaded"]:
        raise ValueError("nonzero standing control")
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": data for arm, track in tracks.items() for k, data in track.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import return_body
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, group in groupby(batches(), key=lambda b: b[0]):
            jobs = []
            for _, layout, first, count in group:
                base = apartment_trial.FIRST if layout == "patch" else return_body.TEST_FIRST
                for seed in range(first, first + count):
                    jobs.append((directory, out, starts[(seed - base) % len(starts)], seed, condition, layout))
            for batch in pool.map(run, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, len(rows), "walks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
