"""Exp335. Complete the nine bends on approaches with a permanently missed second post."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, post_pair_trial, region_trial


def controls(prior):
    from robot import bend_report, guard_report

    groups = bend_report.index(guard_report.read(prior / "returns.tsv"),
                               post_pair_trial.batches, post_pair_trial.ARMS)
    return {key: group for key, group in groups.items()
            if key[0].split("-")[1:3] in (["silent", "first"], ["silent", "neither"])}


def known(group):
    from spider import sonar_route

    ref = group["simple"]
    paths = {}
    for arm in ("simple", "region", "spread", "residual", "regret", "core"):
        row = group[arm]
        if bool(row["bend"]) != bool(ref["bend"]) or row["goal"] != ref["goal"]:
            raise ValueError("different departure or goal")
        if row["bend"]:
            index = sonar_route.OFFSETS.index(float(row["bend"]))
            old = paths.setdefault(index, row)
            if any(row[k] != old[k] for k in row if k not in ("arm", "selected")):
                raise ValueError("different outcomes on the same route")
    if paths and float(ref["bend"]) != 0.:
        raise ValueError("expected a straight sonar choice")
    return paths


def run(job):
    directory, prior, out, start, key, indices = job
    make = leg_trial.controller(directory)
    from robot import menu_trial, post_pair_report, return_walk, route_menu, slide_body
    from spider import sonar_route

    condition, layout, seed = key
    name = f"{condition}-{layout}-{seed}.npz"
    with np.load(prior / name) as z:
        ref = {k: z[f"simple_{k}"] for k in ("signal", "decision", "action", "q")}
    original = post_pair_report.history(ref)
    tracks, rows = {}, []
    for index in indices:
        room = post_pair_trial.scene(start, seed, condition, layout)
        scan = route_menu.Fixed(index, return_walk.SPEEDS)
        body = slide_body.Body(room, region_trial.SECONDS)
        arm = f"path{index}"
        row, trace = return_walk.run(make, room, start["walk"], arm, region_trial.SECONDS, scan=scan, body=body)
        body.record(row, trace)
        menu_trial.match(ref, trace)
        if row["bend"] != sonar_route.OFFSETS[index] or not post_pair_report.same_inputs(
                original, post_pair_report.history(trace)):
            raise ValueError(f"changed departure on {name} {arm}")
        floor, echo, visible, _ = condition.split("-")
        row.update(condition=condition, floor=floor, echo=echo, visible=visible, selected="",
                   distance=room.initial_disc[0], heading=room.initial[0], second=room.centres[0, 1, 1])
        rows.append(row)
        tracks.update({f"{arm}_{k}": v for k, v in trace.items()})
    np.savez_compressed(out / name, **tracks)
    return rows


def main(directory, prior, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write
    from spider import sonar_route

    starts = {s["walk"]: s for s in leg_trial.starts(directory)}
    jobs = []
    for key, group in controls(prior).items():
        paths = known(group)
        if paths:
            missing = sorted(set(range(len(sonar_route.OFFSETS))) - paths.keys())
            jobs.append((directory, prior, out, starts[group["simple"]["walk"]], key, missing))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, batch in enumerate(pool.map(run, jobs), 1):
            rows.extend(batch)
            if n % 48 == 0 or n == len(jobs):
                print(n, "departures,", len(rows), "additional motions", flush=True)
    write(out / "paths.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp332 histories")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.out, args.workers)
