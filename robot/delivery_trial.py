"""Exp364. Only the route chooser loses the four readings between client decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import enclosure_trial as old, frozen_sweep_trial, leg_trial, mirror_trial, transport_trial

CONTROLS = ("still", "stock", "slow")
ROUTES = ("region", "joint", "spinhold", "lookplan")
ARMS = CONTROLS + ROUTES
LONG = "long-all"
CELLS = {LONG: 40, "pilot-all": 24, "long-last": 40, "pilot-last": 24}
PAIRS = ((LONG, "pilot-all"), ("long-last", "pilot-last"), ("long-last", LONG), ("pilot-last", "pilot-all"))
PILOT = ((3580033, "both", "near"), (3580074, "mixed", "near"), (3580143, "both", "large"),
         (3580037, "ordinary", "near"), (3580018, "silent", "large"))


class Last(list):
    def __init__(self):
        super().__init__()
        self.delivered = []

    def append(self, sample):
        from robot import return_scan
        from spider import world2d

        if (len(self) + 1) % return_scan.RATE:
            sample = (np.nan, np.nan, np.nan, world2d.SONAR_MAX)
        super().append(sample)
        self.delivered.append(sample)


def keys():
    return (key for key in old.keys() if key[1].endswith("-echo"))


def pilots():
    for seed, mode, room in PILOT:
        yield f"view-mid-{mode}", old.layout(seed, f"{room}-echo"), seed


def folder(directory, out, cell):
    return directory.parent / "exp358" if cell == LONG else out / cell


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    results = {}
    for cell, seconds in CELLS.items():
        if cell == LONG:
            continue
        last = cell.endswith("-last")
        data, rows = {}, {}
        for arm in ROUTES if last else ARMS:
            if arm == "lookplan" and rows["spinhold"]["bend"] != 0.:
                continue
            buffer = Last() if last else None
            row, track = frozen_sweep_trial.motion(make, key, delays, arm, None, make_scene=old.scene,
                                                   body_type=old.sounder, seconds=seconds, buffer=buffer)
            if last:
                track["delivered"] = np.asarray(buffer.delivered).reshape(-1, 4)
            rows[arm] = row
            data.update({f"{arm}_{k}": v for k, v in track.items() if k != "height_mm"})
        np.savez_compressed(out / cell / mirror_trial.filename(key), **data)
        results[cell] = list(rows.values())
    return results


def main(directory, out, schedule, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    batches = {c: [] for c in CELLS if c != LONG}
    out.mkdir(parents=True, exist_ok=False)
    for cell in batches:
        (out / cell).mkdir()
    jobs = ((directory, out, k) for k in schedule())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(pool.map(run, jobs), 1):
            for cell, rows in group.items():
                batches[cell].extend(rows)
            if i % 128 == 0:
                print(i, "starts,", sum(map(len, batches.values())), "new motions", flush=True)
                for cell, rows in batches.items():
                    write(out / cell / "returns.tsv", rows)
    for cell, rows in batches.items():
        write(out / cell / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347 and the full exp358")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, pilots if args.pilot else keys, args.workers)
