"""Exp332. Reflect the second post across the approach, independently losing either post in the sectors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import math
from pathlib import Path

import numpy as np

from robot import leg_trial, region_trial, wall_trial

FIRST, COUNT = 332000, 48
LAYOUTS = ("along", "across")
MISSED = {"both": (False, False), "first": (False, True), "second": (True, False), "neither": (True, True)}
FACTORS = (wall_trial.FLOORS, wall_trial.ECHOES, tuple(MISSED), ("plain", "ghost"))
ARMS = ("still", "stock", "slow", "region", "simple", "spread", "regret", "core", "residual")


def batches():
    for factors in product(*FACTORS):
        for layout in LAYOUTS:
            yield "-".join(factors), layout, FIRST, COUNT


def scene(start, seed, condition, layout):
    from robot import return_body, slide_trial

    parts = condition.split("-")
    if (layout not in LAYOUTS or not FIRST <= seed < FIRST + COUNT or
            any(k not in options for k, options in zip(parts, FACTORS, strict=True))):
        raise ValueError((seed, condition, layout))
    floor, echo, visible, disc = parts
    block, pose = divmod(seed - FIRST, 12)
    dx, dy = float(start["dx"]), float(start["dy"])
    d = math.hypot(dx, dy)
    distance = d + (.10, .40)[block % 2]
    start = dict(start, dx=dx * distance / d, dy=dy * distance / d)
    a, b = np.random.default_rng([seed, 332]).uniform([.13, .30], [.31, .48])
    side = (-1.) ** (pose + block)
    posts = [(.44 * distance, side * a), (.72 * distance, side * b * (1 if layout == "along" else -1))]
    room = return_body.Room(start, seed, layout, echo, posts=posts)
    room.ghost[:] = disc == "ghost"
    room.hidden[:] = visible == "neither"
    room.missed_posts = np.array([MISSED[visible]])
    if floor != "drag":
        slide_trial.configure(room, floor)
    return room


def policy(arm, speeds):
    from robot import route_menu

    if arm in (*route_menu.ARMS, *route_menu.CHECKS):
        return route_menu.Scan(arm, speeds)
    return wall_trial.policy(arm, speeds)


def check(rows, traces):
    if rows["still"]["touch"] or rows["still"]["loaded"]:
        raise ValueError("nonzero standing control")
    for a, b in combinations(ARMS[1:], 2):
        end = leg_trial.match(traces[a], traces[b])
        if a in ARMS[3:] and any(traces[k]["action"][end:, 3].any() for k in (a, b)):
            raise ValueError("divergence during the scan")
    for arm in ARMS[5:]:
        if rows[arm]["goal"] != rows["simple"]["goal"]:
            raise ValueError("different aim")
        source = rows[arm]["selected"]
        if source:
            if rows[arm]["bend"] != rows[source]["bend"] or rows[arm]["stop"] != rows[source]["stop"]:
                raise ValueError("unsupported route")
            for k, v in traces[source].items():
                np.testing.assert_array_equal(traces[arm][k], v, err_msg=f"{arm} vs {source}: {k}")


def run(job):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import return_walk, route_menu, slide_body

    rows, traces = {}, {}
    for arm in ARMS:
        room = scene(start, seed, condition, layout)
        scan = policy(arm, return_walk.SPEEDS)
        body = slide_body.Body(room, region_trial.SECONDS)
        row, trace = return_walk.run(make, room, start["walk"], arm, region_trial.SECONDS, scan=scan, body=body)
        body.record(row, trace)
        source = None
        if arm in route_menu.CHECKS:
            changed = scan.delta is not None and scan.delta[route_menu.CHECKS.index(arm)] < 0.
            source = "regret" if changed else "spread"
        row.update(condition=condition, floor=condition.split("-")[0], echo=room.condition,
                   visible=condition.split("-")[2], selected=source, distance=room.initial_disc[0],
                   heading=room.initial[0], second=room.centres[0, 1, 1])
        rows[arm], traces[arm] = row, trace
    check(rows, traces)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{a}_{k}": v for a, trace in traces.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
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
