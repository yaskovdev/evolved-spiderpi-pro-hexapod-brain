"""Exp323. Repeat exp320 with camera-based detours only where the route was straight."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import correction_trial, forecast_trial, leg_trial

CONTROLS = (*correction_trial.CONTROLS, "simple")
ARMS = (*CONTROLS, "fresh", "memory")


def compare(rows, tracks):
    base = rows["simple"]
    for arm in ARMS[len(CONTROLS):]:
        row = rows[arm]
        for name in ("scan_s", "used", "gap", "intrusion_cm", "goal"):
            if row[name] != base[name]:
                raise ValueError(f"changed {name} for {arm}")
        if row["eligible"] != (base["bend"] == 0.):
            raise ValueError("wrong route eligibility")
        original, other = tracks["simple"], tracks[arm]
        end = leg_trial.match(original, other)
        if any(np.any(track["action"][end:, 3]) for track in (original, other)):
            raise ValueError("changed motion before departure")
        if base["bend"] == row["bend"]:
            for field in original:
                np.testing.assert_array_equal(original[field], other[field], err_msg=field)
        elif not row["eligible"]:
            raise ValueError("changed a nonzero or absent proposal")


def run(job):
    directory, out, start, seed, condition, layout = job
    make, first, seconds, room = correction_trial.setup(directory, start, seed, condition, layout)
    from robot import return_walk, visual_route

    rows, tracks = {}, {}
    for arm in ARMS:
        visual = arm in visual_route.ARMS
        scan = (visual_route.Scan(arm, return_walk.SPEEDS) if visual else
                forecast_trial.route(arm, return_walk.SPEEDS, {}))
        row, track = return_walk.run(make, room(), start["walk"], arm, seconds, first=first, scan=scan)
        row["goal"] = scan.goal if row["bend"] is not None else None
        eligible = visual and len(scan.costs) > 0
        row.update(selected=None, eligible=int(eligible), cells=len(scan.cells) if visual else 0,
                   older=int((scan.cells[:, 2] < 1.).sum()) if visual else 0)
        if visual or arm == "simple":
            row["selected"] = "half" if scan.reduced else "region"
            if eligible and row["bend"]:
                row["selected"] = "visual"
        if visual:
            track.update(cells=scan.cells, costs=scan.costs)
        rows[arm], tracks[arm] = row, track
    compare(rows, tracks)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    starts = leg_trial.starts(directory)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in forecast_trial.batches():
            jobs = [(directory, out, starts[i % len(starts)], first + i, condition, layout) for i in range(count)]
            for batch in pool.map(run, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, layout, len(rows), "walks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
