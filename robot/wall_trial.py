"""Exp326. Cross the two floor-sensor faults on the same six-leg approaches, not on different draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import math
from pathlib import Path

import numpy as np

from robot import forecast_trial, leg_trial, region_trial, visual_trial

FIRST, COUNT = 326000, 48
LAYOUTS = ("splay", "stagger")
FLOORS = ("drag", "mu34")
ECHOES = ("ordinary", "silent")
FACTORS = (FLOORS, ECHOES, ("shown", "hidden"), ("plain", "ghost"))
ARMS = (*visual_trial.CONTROLS, "memory", "centre", "spread")


def batches():
    for factors in product(*FACTORS):
        for i, layout in enumerate(LAYOUTS):
            yield "-".join(factors), layout, FIRST + COUNT * i, COUNT


def scene(start, seed, condition, layout):
    from robot import return_body, slide_trial

    floor, echo, furniture, disc = condition.split("-")
    index = seed - FIRST - LAYOUTS.index(layout) * COUNT
    if not 0 <= index < COUNT or any(k not in v for k, v in zip(condition.split("-"), FACTORS, strict=True)):
        raise ValueError((seed, condition, layout))
    block, pose = divmod(index, 12)
    dx, dy = float(start["dx"]), float(start["dy"])
    d = math.hypot(dx, dy)
    distance = d + .30 * (block % 2)
    start = dict(start, dx=dx * distance / d, dy=dy * distance / d)
    sign = (-1.) ** (pose + block)
    offset = (.14, .20, .26, .32)[(pose // 2 + block) % 4]
    x, y = .46 * distance, sign * offset
    gap = (.69, .81)[(pose // 2 + block // 2) % 2]
    second = (x + .29, y + sign * .16) if layout == "splay" else (x + .24, y - sign * gap)
    room = return_body.Room(start, seed, layout, echo, posts=[(x, y), second])
    room.hidden[:] = furniture == "hidden"
    room.ghost[:] = disc == "ghost"
    if floor != "drag":
        slide_trial.configure(room, floor)
    return room


def policy(arm, speeds):
    from robot import return_causes, visual_route

    if arm in return_causes.ARMS:
        return return_causes.Scan(arm, speeds)
    if arm == "memory":
        return visual_route.Scan(arm, speeds)
    return forecast_trial.route(arm, speeds, {})


def compare(rows, tracks):
    for a, b in combinations(ARMS[1:], 2):
        end = leg_trial.match(tracks[a], tracks[b])
        if a in ARMS[3:] and any(tracks[k]["action"][end:, 3].any() for k in (a, b)):
            raise ValueError("command changed during the shared scan")
    if rows["still"]["touch"] or rows["still"]["loaded"]:
        raise ValueError("nonzero standing control")
    for arm in ("memory", "centre", "spread"):
        if rows[arm]["goal"] != rows["simple"]["goal"]:
            raise ValueError("goal changed")
        ref = rows[arm]["selected"]
        if ref == "memory" and not (rows["simple"]["bend"] == 0. and rows["memory"]["bend"]):
            raise ValueError("invalid visual detour")
        if arm != ref:
            for field, values in tracks[ref].items():
                np.testing.assert_array_equal(tracks[arm][field], values, err_msg=f"{arm}: {field}")
            if rows[arm]["stop"] != rows[ref]["stop"] or rows[arm]["bend"] != rows[ref]["bend"]:
                raise ValueError("mismatched route")


def run(job):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import return_walk, slide_body

    rows, tracks = {}, {}
    for arm in ARMS:
        room = scene(start, seed, condition, layout)
        scan = policy(arm, return_walk.SPEEDS)
        body = slide_body.Body(room, region_trial.SECONDS)
        row, trace = return_walk.run(make, room, start["walk"], arm, region_trial.SECONDS, scan=scan, body=body)
        body.record(row, trace)
        row.update(condition=condition, floor=condition.split("-")[0], echo=room.condition,
                   goal=scan.goal if row["bend"] is not None else None, selected=None,
                   distance=room.initial_disc[0], heading=room.initial[0])
        if arm in ("memory", "centre", "spread"):
            row["selected"] = "memory" if len(scan.costs) and row["bend"] else "simple"
        rows[arm], tracks[arm] = row, trace
    compare(rows, tracks)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{a}_{k}": v for a, track in tracks.items() for k, v in track.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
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
