"""Exp458. Compare one checked side step with waiting, then extend only confirmed timeouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, command_feedback, coverage_trial, feedback_trial as base, phase_trial
from robot import placement_trial as grid, sight_opportunities as sight

SHORT, FINISH = base.SECONDS, 64
CONTROLS = (*grid.ARMS, "pause", "age", "pair")
ARMS = (*CONTROLS, "wait", "step")


def simulate(directory, folder, seed, delay, setup, arm):
    from robot import client_step, client_step_audit, return_walk, view_coverage

    if arm in view_coverage.MODES:
        return coverage_trial.simulate(directory, folder, seed, delay, setup, arm)
    scans, options = {}, {}
    parent = arm
    if arm in client_step.MODES:
        parent = "spinhold"
        scans = {(w, parent): client_step.Scan(arm, return_walk.SPEEDS) for w in base.client.WATCHES}
        options = dict(scans=scans, step=True, check_motion=partial(client_step_audit.verify, scans=scans))
    rows, traces = base.execute(directory, folder, seed, delay, "copy", *setup, arms=(parent,), **options)
    return rows, traces, scans


def order(scan, trace, original, row):
    from robot import client_step_audit, region_report, settle_trial

    start = client_step_audit.fork(original, trace, scan)
    mark = int(row["mark_tick"]) if row["mark_tick"] else None
    lateral = np.flatnonzero(trace["action"][:mark, 2])
    if bool(len(lateral)) != (scan.mode == "step" and start is not None):
        raise ValueError("search step missing or not authorised")
    if len(lateral):
        if (start != lateral[0] or scan.mode != "step" or not np.all(np.diff(lateral) == 1)
                or not np.all(trace["action"][lateral, 2] == .5 * scan.side)):
            raise ValueError("unexplained lateral movement")
        end = int(lateral[-1] + 1)
        q = trace["q"]
        delta = settle_trial.rotate(q[end, :2] - q[start, :2], -settle_trial.heading(q[start]))
        distance = 100 * delta[1]
        during = trace["touch"][start * region_report.STEPS:end * region_report.STEPS].any()
    else:
        end, distance, during = None, 0., False
    return dict(checks=len(scan.checks), opportunity=None if scan.choice is None else scan.choice + 1,
                side=scan.side, orders=len(scan.lateral), first_move=start, end_tick=end, lateral_cm=distance,
                during=int(during),
                left_gap=scan.checks[-1][1].get(1) if scan.checks else None,
                right_gap=scan.checks[-1][1].get(-1) if scan.checks else None)


def describe(row, trace, arm, delay, seed):
    load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
    return dict(row, arm=arm, cell=base.cell(seed), delays=delay, digest=blank_turn_trial.digest(trace),
                physical=base.physical(trace), any_load=int(load), any_clean=int(load and not int(row["touch"])))


def extension(before, after, a, b):
    from robot import echo_clock, watch_audit

    if (phase_trial.source(before) != "long" or before["mark_tick"] != after["mark_tick"]
            or len(a["action"]) != SHORT * echo_clock.HZ or len(b["action"]) < len(a["action"])
            or a.keys() != b.keys()):
        raise ValueError("not the same confirmed approach")
    watch_audit.compare(b, a, False)


def run(job):
    directory, seed, expected = job
    base.calibrated(directory)
    short, long = (base.setup(directory, seed, seconds) for seconds in (SHORT, FINISH))
    for a, b in zip(short[1:], long[1:], strict=True):
        np.testing.assert_array_equal(a, b[:SHORT])
    rooms = {w: grid.scene(*short[0][:3], seed, w, "ordinary") for w in base.client.WATCHES}
    results = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for delay in command_feedback.DELAYS:
            openings = {}
            for arm in ARMS:
                rows, traces, scans = simulate(directory, folder, seed, delay, short, arm)
                if arm == "spinhold":
                    control = traces
                if any(phase_trial.source(r) == "long" for r in rows.values()):
                    continued, full, _ = simulate(directory, folder, seed, delay, long, arm)
                for key, row in rows.items():
                    watch, _ = key
                    trace = traces[key]
                    record = describe(row, trace, arm, delay, seed)
                    extra = dict(checks=0, opportunity=None, side=None, orders=0, first_move=None, end_tick=None,
                                 lateral_cm=0., during=0, left_gap=None, right_gap=None)
                    if arm in CONTROLS:
                        ref = expected.pop((delay, watch, arm))
                        if any(ref[k] != str(v) for k, v in record.items()):
                            raise ValueError(f"changed exp457 walk: {seed} {watch} {delay} {arm}")
                        stats = {k: ref[k] for k in ("reason", "frame_pair", "raw_pair", "usable_pair", "max_m")}
                    else:
                        scan = scans[key]
                        extra = order(scan, trace, control[key], row)
                        if arm == "wait":
                            openings[watch] = scan.checks
                        elif openings[watch] != scan.checks:
                            raise ValueError("Step and Wait had different opportunities")
                        if scan.choice is None and record["digest"] != blank_turn_trial.digest(control[key]):
                            raise ValueError("unexplained change after veto")
                        info, _ = sight.prefix(row, rooms[watch], trace, short[1])
                        stats = {k: info[k] for k in ("reason", "frame_pair", "raw_pair", "usable_pair", "max_m")}
                    results.append(dict(record, **extra, **stats, budget="short", original=""))
                    if phase_trial.source(row) == "long":
                        extension(row, continued[key], trace, full[key])
                        longer = describe(continued[key], full[key], arm, delay, seed)
                        results.append(dict(longer, **extra, **stats, budget="finish", original=record["digest"]))
    if expected:
        raise ValueError("unmatched short control")
    return results


def baseline(source, seeds):
    from robot import guard_report

    groups = {s: {} for s in seeds}
    for r in guard_report.read(source / "motions.tsv"):
        group = groups[int(r["seed"])]
        key = r["delays"], r["layout"], r["arm"]
        if key in group:
            raise ValueError("duplicate control")
        group[key] = r
    keys = set(product(command_feedback.DELAYS, base.client.WATCHES, CONTROLS))
    if any(g.keys() != keys for g in groups.values()):
        raise ValueError("incomplete exp457 table")
    return groups


def main(directory, source, out, seeds, workers):
    base.calibrated(directory)
    from robot import guard_report
    from robot.mat_replay import write

    controls = baseline(source, seeds)
    out.mkdir(exist_ok=True, parents=True)
    paths = {out / f"part-{s}.tsv": s for s in seeds}
    missing = {p: s for p, s in paths.items() if not p.exists()}
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(run, ((directory, s, controls[s]) for s in missing.values()))
        for i, (path, seed) in enumerate(paths.items(), 1):
            if path in missing:
                write(path.with_suffix(".tmp"), next(jobs))
                path.with_suffix(".tmp").replace(path)
            rows = guard_report.read(path)
            if any(int(r["seed"]) != seed for r in rows):
                raise ValueError("wrong checkpoint")
            records.extend(rows)
            if not i % 4 or i == len(paths):
                print(i, "of", len(paths), "placements,", len(records), "walks", flush=True)
    write(out / "motions.tsv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="exp457 folder containing motions.tsv")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.source, args.out, base.COPY_PILOT if args.pilot else base.COPY_SEEDS, args.workers)
