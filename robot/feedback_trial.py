"""Exp438 and exp454. Change only the odometer's history of orders, not how the legs receive them."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, client_trial as client, command_feedback as feedback, late_command, leg_trial
from robot import placement_trial as grid, sector_blocks, transport_trial, watch_trial

SEEDS = range(4380000, 4380256)
PILOT = (4389000, 4389001)
COPY_SEEDS = range(4540000, 4540256)
COPY_PILOT = (4549000, 4549001)
SECONDS = 40


def cell(seed):
    for pilot, seeds in ((PILOT, SEEDS), (COPY_PILOT, COPY_SEEDS)):
        if seed in pilot:
            return pilot.index(seed) * (len(grid.CELLS) - 1)
        if seed in seeds:
            return seeds.index(seed) // 2
    raise ValueError("unregistered feedback trial")


def estimates(seed):
    return feedback.SOURCES if seed in COPY_SEEDS or seed in COPY_PILOT else feedback.ESTIMATES


def inputs(directory, seed):
    return grid.inputs(directory, seed, index=cell(seed))


def setup(directory, seed, seconds=SECONDS):
    from robot import placement_audit

    start = inputs(directory, seed)
    pose = placement_audit.start_pose(seed, start, index=cell(seed))
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    sectors, _ = client.blocks(sector_blocks.library(directory), pose["walk"], seed, seconds)
    tape = feedback.sample(directory.parent / "exp366/commands.tsv", seed, seconds)
    return start, ages, sectors, tape


def execute(directory, folder, seed, delays, estimate, start, ages, sectors, tape, *, arms=grid.ARMS,
            scans=None, check_motion=None, step=False):
    from robot import feedback_audit, watch_audit, window_audit

    def scene(*args):
        room = grid.scene(*args)
        if len(tape) > len(room.hidden):
            from robot import early_trial

            if len(tape) != early_trial.SECONDS:
                raise ValueError("unexpected extended sensor clock")
            early_trial.extend(room)
        room.old_echo = True
        sector_blocks.inject(room, "block", {"block": sectors})
        return room

    check = None
    dispatch = late_command.Dispatch
    if estimate is not None:
        options = dict(tape=tape, delays=delays, estimate=estimate)
        dispatch = partial(feedback.Dispatch, **options)
        check = partial(feedback_audit.verify, **options)
    if scans is None:
        scans = dict.fromkeys(product(client.WATCHES, arms))
    batch = watch_trial.run((directory, folder, seed), cells=[("current", w) for w in client.WATCHES],
                            room_type=scene, sample=inputs, arms=arms, scans=scans, limit=len(tape),
                            dispatch_type=dispatch)
    rows = {(r["layout"], r["arm"]): blank_turn_trial.strings(r) for r in batch}
    tracks = {}
    for watch in client.WATCHES:
        group = {a: rows[watch, a] for a in arms}
        traces, records = watch_audit.replay(folder, (grid.CONDITION, watch, seed), "current", group, start,
                                             ages, None, tape=sectors, old_echo=True, limit=len(tape),
                                             room_type=scene, check_clock=check, check_motion=check_motion, step=step)
        for r in records:
            a = r["arm"]
            tracks[watch, a] = traces[a]
            group[a].update(blank_turn_trial.strings(r))
    _, disc, scale, _, _ = start
    for a in arms:
        full = tracks["patch", a]
        n, stop = len(full["action"]), rows["patch", a]["stop"]
        crossed, _ = watch_audit.boundary(full["q"][:n + 1], stop, disc, scale, full["initial"], "pilot", n + 1)
        window_audit.compare(full, tracks["pilot", a], stop, rows["pilot", a]["stop"], crossed, 0)
    return rows, tracks


def constant(directory, folder, seed, start, ages, sectors):
    tape = np.full((SECONDS, 2), 2)
    tape[0] = 8
    args = start, ages, sectors, tape
    old, original = execute(directory, folder, seed, "ordinary", None, *args)
    new, actual = execute(directory, folder, seed, "ordinary", "applied", *args)
    if old != new:
        raise ValueError("constant delay changed an exp367 score")
    for key, trace in original.items():
        if trace.keys() | {"feedback"} != actual[key].keys():
            raise ValueError("incomplete clock comparison")
        for name, value in trace.items():
            np.testing.assert_array_equal(actual[key][name], value, err_msg=name)


def physical(trace):
    return blank_turn_trial.digest(dict(action=trace["action"][:, :3], q=trace["q"],
                                        touch=trace["touch"], belly=trace["belly"]))


def calibrated(directory):
    leg_trial.controller(directory)
    from spider import memory_map

    if memory_map.EXTENT != 15.2 or memory_map.cell(0., 0.) != memory_map.cell.py_func(0., 0.):
        raise ValueError("not the compiled exp297 map")


def run(job):
    directory, seed = job
    calibrated(directory)
    from robot import feedback_audit

    args = setup(directory, seed)
    records = []
    variants = estimates(seed)
    copy = "copy" in variants
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if seed in PILOT:
            constant(directory, folder, seed, *args[:-1])
        for delays in feedback.DELAYS:
            for estimate in variants:
                rows, tracks = execute(directory, folder, seed, delays, estimate, *args)
                if estimate == variants[0]:
                    reference = tracks
                    travel = {k: feedback_audit.travel(rows[k], t, args[-1], delays, copy=copy)
                              for k, t in tracks.items()}
                    if seed in COPY_PILOT:
                        old, reply = execute(directory, folder, seed, delays, "reply", *args)
                        if old != rows or any(blank_turn_trial.digest(t) != blank_turn_trial.digest(reply[k])
                                              for k, t in tracks.items()):
                            raise ValueError("Copy did not reproduce Reply")
                for key, row in rows.items():
                    trace, error = tracks[key], travel[key]
                    first = feedback_audit.prefix(reference[key], trace)
                    if copy:
                        row["origin_cm"] = error["origin"][estimate]
                        row["unsupported"] = feedback_audit.unsupported(trace) if key[1] == "joint" else ""
                        if estimate == "intent" and key[1] == "stock":
                            if blank_turn_trial.digest(reference[key]) != blank_turn_trial.digest(trace):
                                raise ValueError("Stock did not send its own proposal")
                    records.append(dict(row, delays=delays, estimate=estimate, cell=cell(seed),
                                        digest=blank_turn_trial.digest(trace), physical=physical(trace),
                                        samples=error["samples"], excluded=error["reason"], rms_cm=error[estimate],
                                        **first))
    return records


def main(directory, out, seeds, workers):
    calibrated(directory)
    from robot import guard_report
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    paths = {out / f"part-{s}.tsv": s for s in seeds}
    missing = {p: s for p, s in paths.items() if not p.exists()}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(run, ((directory, seed) for seed in missing.values()))
        for i, (path, seed) in enumerate(paths.items(), 1):
            if path in missing:
                write(path.with_suffix(".tmp"), next(jobs))
                path.with_suffix(".tmp").replace(path)
            batch = guard_report.read(path)
            keys = product(feedback.DELAYS, estimates(seed), client.WATCHES, grid.ARMS)
            for key, r in zip(keys, batch, strict=True):
                if int(r["seed"]) != seed or (r["delays"], r["estimate"], r["layout"], r["arm"]) != key:
                    raise ValueError("unexpected motion in checkpoint")
            rows.extend(batch)
            if i % 4 == 0 or i == len(seeds):
                print(i, "of", len(seeds), "starts,", len(rows), "motions checked", flush=True)
    write(out / "motions.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--copy", action="store_true", help="exp454: vary the order credited at each reply")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=len(SEEDS))
    args = parser.parse_args()
    if args.first < 0 or args.count < 1 or args.first + args.count > len(SEEDS):
        parser.error("invalid shard")
    pilot, seeds = (COPY_PILOT, COPY_SEEDS) if args.copy else (PILOT, SEEDS)
    main(args.directory, args.out, pilot if args.pilot else seeds[args.first:args.first + args.count], args.workers)
