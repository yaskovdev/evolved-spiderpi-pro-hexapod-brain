"""Exp457. Match the exp454 Copy walks and change only the search after a blank sweep."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import blank_turn_trial, command_feedback, feedback_trial as base, placement_trial as grid
from robot import sight_opportunities as sight


def baseline(source, seeds):
    from robot import feedback_report, guard_report

    groups = feedback_report.collect(guard_report.read(source / "motions.tsv"), seeds)
    return {s: {(delay, watch, arm): groups[s, watch, delay]["copy", arm]
                for delay, watch, arm in product(command_feedback.DELAYS, base.client.WATCHES, grid.ARMS)}
            for s in seeds}


def simulate(directory, folder, seed, delay, setup, mode=None):
    from robot import coverage_audit, return_walk, view_coverage

    options, scans = {}, {}
    if mode is not None:
        scans = {(w, "spinhold"): view_coverage.Scan(mode, return_walk.SPEEDS) for w in base.client.WATCHES}
        options = dict(arms=("spinhold",), scans=scans, check_motion=partial(coverage_audit.verify, scans=scans))
    rows, traces = base.execute(directory, folder, seed, delay, "copy", *setup, **options)
    return rows, traces, scans


def run(job):
    directory, seed, expected = job
    base.calibrated(directory)
    from robot import coverage_audit, view_coverage

    setup = base.setup(directory, seed)
    start, ages = setup[:2]
    rooms = {w: grid.scene(*start[:3], seed, w, "ordinary") for w in base.client.WATCHES}
    results, forecasts, slots = [], [], []
    with TemporaryDirectory() as tmp:
        for delay in command_feedback.DELAYS:
            for mode in (None, *view_coverage.MODES):
                rows, traces, scans = simulate(directory, Path(tmp), seed, delay, setup, mode)
                if mode is None:
                    control = traces
                if mode == "age":
                    age = traces
                for key, row in rows.items():
                    watch, arm = key
                    trace = traces[key]
                    row.update(digest=blank_turn_trial.digest(trace), physical=base.physical(trace))
                    request = moved = versus_age = switch = None
                    if mode is None:
                        ref = expected.pop((delay, watch, arm))
                        if any(ref[k] != v for k, v in row.items()):
                            raise ValueError(f"changed Copy replay: {seed} {delay} {key}")
                    else:
                        scan = scans[key]
                        switch = scan.switch
                        request, moved = coverage_audit.fork(control[key], trace)
                        if mode == "pair":
                            _, versus_age = coverage_audit.fork(age[key], trace)
                        if request is None and blank_turn_trial.digest(control[key]) != row["digest"]:
                            raise ValueError("changed history without a changed request")
                        for j, scores in enumerate(scan.forecasts):
                            choice = scores.argmax()
                            forecasts.append(dict(seed=seed, layout=watch, delays=delay, arm=mode,
                                                  second=switch + j, choice=choice,
                                                  **{f"score_{i}": v for i, v in enumerate(scores.flat)}))
                    stats, windows = sight.prefix(row, rooms[watch], trace, ages)
                    if arm == "spinhold":
                        slots.extend(dict(seed=seed, layout=watch, delays=delay, arm=mode or arm, **slot)
                                     for slot in windows)
                    load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
                    stats["search_seconds"] = stats.pop("seconds")
                    results.append(dict(row, arm=mode or arm, cell=base.cell(seed), delays=delay,
                                        any_load=int(load), any_clean=int(load and not int(row["touch"])),
                                        switch=switch, first_request=request, first_move=moved, vs_age=versus_age,
                                        **stats))
    if expected:
        raise ValueError("missing controls")
    return results, forecasts, slots


def main(directory, source, out, seeds, workers):
    base.calibrated(directory)
    from robot import guard_report, view_coverage
    from robot.mat_replay import write

    controls = baseline(source, seeds)
    out.mkdir(parents=True, exist_ok=True)
    targets = {out / f"part-{s}.tsv": s for s in seeds}
    missing = {p: s for p, s in targets.items() if not p.exists()}
    rows, turns, windows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(run, ((directory, s, controls[s]) for s in missing.values()))
        for j, (path, seed) in enumerate(targets.items(), 1):
            scores = out / f"scores-{seed}.tsv"
            slots = out / f"slots-{seed}.tsv"
            if path in missing:
                new, plans, opportunities = next(jobs)
                write(slots, opportunities)
                if plans:
                    write(scores, plans)
                write(path.with_suffix(".tmp"), new)
                path.with_suffix(".tmp").replace(path)
            batch = guard_report.read(path)
            keys = {(r["delays"], r["layout"], r["arm"]) for r in batch if int(r["seed"]) == seed}
            wanted = product(command_feedback.DELAYS, base.client.WATCHES, (*grid.ARMS, *view_coverage.MODES))
            if len(batch) != len(keys) or keys != set(wanted):
                raise ValueError(f"incomplete coverage batch: {seed}")
            rows.extend(batch)
            windows.extend(guard_report.read(slots))
            if scores.exists():
                turns.extend(guard_report.read(scores))
            if not j % 4 or j == len(targets):
                print(j, "of", len(seeds), "starts,", len(rows), "motions,", len(turns), "forecasts", flush=True)
    write(out / "motions.tsv", rows)
    write(out / "slots.tsv", windows)
    if turns:
        write(out / "forecasts.tsv", turns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp366")
    parser.add_argument("source", type=Path, help="exp454 results including motions.tsv")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.source, args.out, base.COPY_PILOT if args.pilot else base.COPY_SEEDS, args.workers)
