"""Exp367. One delayed decision after translation, with the route chooser and sensor clocks frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from robot import delivery_trial, enclosure_trial, frozen_sweep_trial, late_command, leg_trial, mirror_trial
from robot import omit_trial, transport_trial

FIRST, COUNT, SECONDS = 3670000, 128, 24
ARMS = frozen_sweep_trial.CONTROLS
ROOMS = ("near", "large")


def layout(seed, room):
    if room not in ROOMS:
        raise ValueError(room)
    if enclosure_trial.FIRST <= seed < enclosure_trial.FIRST + enclosure_trial.COUNT:
        return enclosure_trial.layout(seed, room + "-echo")
    if not FIRST <= seed < FIRST + COUNT:
        raise ValueError(seed)
    shape = frozen_sweep_trial.layout(frozen_sweep_trial.FIRST + seed - FIRST, False)
    return f"{shape}-{room}-echo"


def keys():
    for seed, mode, room in product(range(FIRST, FIRST + COUNT), omit_trial.MODES, ROOMS):
        yield f"view-mid-{mode}", layout(seed, room), seed


def draw(seed, name):
    if layout(seed, name.split("-")[2]) != name:
        raise ValueError(name)
    return enclosure_trial.placement(seed, name)


def scene(key):
    return enclosure_trial.scene(key, sample=draw)


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    results = {}
    for clock in late_command.CLOCKS:
        rows, data = [], {}
        for arm in ARMS if clock == "now" else ARMS[1:]:
            dispatch = late_command.Dispatch(clock)
            buffer = delivery_trial.Last() if arm in delivery_trial.ROUTES else None
            row, track = frozen_sweep_trial.motion(make, key, delays, arm, None, make_scene=scene,
                                                   body_type=enclosure_trial.sounder, seconds=SECONDS, buffer=buffer,
                                                   dispatch=dispatch)
            if buffer is not None:
                track["delivered"] = np.asarray(buffer.delivered).reshape(-1, 4)
            track.update(queue=np.asarray(dispatch.log).reshape(-1, 6), yaw=np.asarray(dispatch.yaw))
            row.update(event=dispatch.event, pending=int(dispatch.rest and row["stop"] != "rest"))
            rows.append(row)
            data.update({f"{arm}_{k}": v for k, v in track.items() if k != "height_mm"})
        np.savez_compressed(out / clock / mirror_trial.filename(key), **data)
        results[clock] = rows
    return results


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    groups = {clock: [] for clock in late_command.CLOCKS}
    for clock in groups:
        (out / clock).mkdir()
    jobs = ((directory, out, key) for key in (delivery_trial.pilots() if pilot else keys()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(run, jobs), 1):
            for clock in groups:
                groups[clock].extend(batch[clock])
            if i % 64 == 0:
                print(i, "starts,", sum(map(len, groups.values())), "motions", flush=True)
    for clock, rows in groups.items():
        write(out / clock / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
