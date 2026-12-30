"""Exp329. Run only missing paths. Every simulated path starts before the first observation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, region_trial, wall_trial


def eligible(group):
    bend = group["simple"]["bend"]
    return bool(bend) and not float(bend)


def replay(ref):
    from robot import bend_report, cause_report, return_scan, route_menu

    reports, views = bend_report.history(ref["action"], ref["signal"], ref["decision"])
    scan, _ = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                  views[-1, 11:13], route_menu.Scan("default", None))
    if scan.table is None:
        raise ValueError("expected Simple to go straight")
    return scan


def match(ref, trace):
    end = leg_trial.match(ref, trace)
    if any(z["action"][end:, 3].any() for z in (ref, trace)):
        raise ValueError("route changed the shared scan")


def run(job):
    directory, prior, out, start, key, group = job
    make = leg_trial.controller(directory)
    from robot import return_walk, route_menu, slide_body
    from spider import sonar_route

    condition, layout, seed = key
    name = f"{condition}-{layout}-{seed}.npz"
    with np.load(prior / name) as z:
        ref = {k: z["simple_" + k] for k in ("signal", "decision", "action", "q")}
    old = replay(ref)
    if old.goal != int(group["simple"]["goal"]):
        raise ValueError("changed goal on replay")
    chosen = route_menu.select(old.table)
    required = set(chosen.values())
    if condition.endswith("-silent-shown-ghost"):
        required.update(range(len(sonar_route.OFFSETS)))
    known = {0, sonar_route.OFFSETS.index(float(group["memory"]["bend"]))}
    rows, tracks = [], {}
    for index in sorted(required - known):
        arm = f"path{index}"
        rule = next((k for k, v in chosen.items() if v == index), None)
        scan = (route_menu.Scan(rule, return_walk.SPEEDS) if rule else
                route_menu.Fixed(index, return_walk.SPEEDS))
        room = wall_trial.scene(start, seed, condition, layout)
        body = slide_body.Body(room, region_trial.SECONDS)
        row, trace = return_walk.run(make, room, start["walk"], arm, region_trial.SECONDS, scan=scan, body=body)
        body.record(row, trace)
        match(ref, trace)
        if rule:
            np.testing.assert_array_equal(scan.table, old.table)
        if scan.goal != old.goal or row["bend"] != sonar_route.OFFSETS[index]:
            raise ValueError("wrong motion for this choice")
        row.update(condition=condition, floor=condition.split("-")[0], echo=room.condition, goal=scan.goal,
                   selected=arm, distance=room.initial_disc[0], heading=room.initial[0])
        rows.append(row)
        tracks.update({f"{arm}_{k}": data for k, data in trace.items()})
    if tracks:
        np.savez_compressed(out / name, **tracks)
    return name, old.table, rows


def main(directory, prior, out, workers):
    leg_trial.controller(directory)
    from robot import bend_report, guard_report
    from robot.mat_replay import write

    starts = {r["walk"]: r for r in leg_trial.starts(directory)}
    groups = bend_report.index(guard_report.read(prior / "returns.tsv"), wall_trial.batches, wall_trial.ARMS)
    jobs = [(directory, prior, out, starts[g["simple"]["walk"]], key, g)
            for key, g in groups.items() if eligible(g)]
    out.mkdir(parents=True, exist_ok=True)
    names, tables, rows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, costs, additions in pool.map(run, jobs):
            names.append(name)
            tables.append(costs)
            rows.extend(additions)
            if len(names) % 96 == 0 or len(names) == len(jobs):
                print(len(names), "straight departures,", len(rows), "new walks", flush=True)
    np.savez_compressed(out / "costs.npz", names=names, costs=tables)
    write(out / "paths.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp326 motion histories")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.out, args.workers)
