"""Exp337. Branch only at the first waypoint of each previously scored detour."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import leg_trial, post_pair_trial, region_trial

RULES = dict(taper=.5, back=0., cross=-.5)
INDEX = range(1, 9)


def menus(prior, fixed):
    from robot import common_route_report as report, guard_report, region_report

    groups = report.trial.controls(prior)
    extra = defaultdict(list)
    for row in guard_report.read(fixed / "paths.tsv"):
        extra[region_report.key(row)].append(row)
    for key, g in groups.items():
        if key[0].endswith("-silent-first-ghost"):
            yield key, g, report.expand(g, extra[key])


def match(old, trace, handoff):
    from robot import menu_trial, post_pair_report

    menu_trial.match(old, trace)
    if not post_pair_report.same_inputs(post_pair_report.history(old), post_pair_report.history(trace)):
        raise ValueError("different departure")
    stop = len(trace["action"]) if handoff is None else handoff
    np.testing.assert_array_equal(trace["action"][:stop], old["action"][:stop])
    if handoff is None:
        for k in old:
            np.testing.assert_array_equal(trace[k], old[k], err_msg=k)


def run(job):
    directory, prior, fixed, out, start, key, ref, paths = job
    make = leg_trial.controller(directory)
    from robot import return_walk, route_menu, slide_body
    from spider import sonar_route

    condition, layout, seed = key
    name = f"{condition}-{layout}-{seed}.npz"
    rows, tracks = [], {}
    with np.load(prior / name) as a, np.load(fixed / name) as b:
        for i in INDEX:
            path = f"path{i}"
            source = paths[path]["arm"]
            old = {k: (b if source == path else a)[f"{source}_{k}"]
                   for k in ("signal", "decision", "q", "action", "belly", "touch")}
            first = sonar_route.OFFSETS[i]
            for rule, scale in RULES.items():
                arm = f"{rule}{i}"
                room = post_pair_trial.scene(start, seed, condition, layout)
                scan = (route_menu.Scan("residual", return_walk.SPEEDS) if first == float(ref["bend"]) else
                        route_menu.Fixed(i, return_walk.SPEEDS))
                scan.second_fraction = scale
                body = slide_body.Body(room, region_trial.SECONDS)
                row, trace = return_walk.run(make, room, start["walk"], arm, region_trial.SECONDS, scan=scan, body=body)
                body.record(row, trace)
                if row["goal"] != int(ref["goal"]) or row["bend"] != first:
                    raise ValueError("changed aim or first offset")
                handoff = next((int(t[0]) for t, r in zip(trace["decision"], scan.records, strict=True)
                                if r["leg"][0] > 0), None)
                match(old, trace, handoff)
                row.update(condition=condition, rule=rule, exit_cm=100 * first * scale, handoff=handoff)
                rows.append(row)
                tracks.update({f"{arm}_{k}": v for k, v in trace.items()})
    np.savez_compressed(out / name, **tracks)
    return rows


def main(directory, prior, fixed, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = {r["walk"]: r for r in leg_trial.starts(directory)}
    jobs = [(directory, prior, fixed, out, starts[g["residual"]["walk"]], key, g["residual"], paths)
            for key, g, paths in menus(prior, fixed) if g["residual"]["bend"]]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, batch in enumerate(pool.map(run, jobs), 1):
            rows.extend(batch)
            if n % 20 == 0 or n == len(jobs):
                write(out / "paths.tsv", rows)
                print(n, "departures,", len(rows), "continuations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp332")
    parser.add_argument("fixed", type=Path, help="exp335")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.prior, args.fixed, args.out, args.workers)
