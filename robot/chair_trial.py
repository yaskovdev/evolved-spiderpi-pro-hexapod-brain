"""Exp459. Move one chair in each direction, holding the client, goal and error draws fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from robot import blank_turn_trial, command_feedback, feedback_trial as base, finish_step_trial as deadline
from robot import phase_trial, placement_trial as grid, sector_blocks, transport_trial, watch_trial

SEEDS = range(4590000, 4590512)
PILOT = range(4599000, 4599004)
STREAMS = ("native", "block")
VARIANTS = {"copy": grid.ARMS, "prior": ("joint", "spinhold"), "intent": ("joint", "spinhold")}
BUDGETS = ("short", "finish")


def clocks(directory, seed):
    n = deadline.FINISH
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=n)
    sectors = sector_blocks.sequences(directory, seed, n)["block"]
    orders = command_feedback.sample(directory.parent / "exp366/commands.tsv", seed, n)
    return ages, sectors, orders


def inputs(furniture, seed, layout, tape):
    from robot import chair_room

    room = chair_room.Room(furniture, seed, layout)
    ages, sectors, orders = tape
    geometry = dict(legs=furniture.legs, box=furniture.boxes[0].corners(), bounds=room.bounds,
                    goal=room.initial_disc, heading=room.initial)
    noise = dict(ages=ages, sectors=sectors, orders=orders, hidden=room.hidden, ghost=room.ghost)
    return blank_turn_trial.digest(geometry), blank_turn_trial.digest(noise)


def simulate(directory, folder, seed, layout, stream, delay, estimate, arms, seconds, furniture, tape, *,
             scans=None, check_route=None, observe=None):
    from robot import chair_room, early_trial, feedback_audit, watch_audit

    ages, sectors, orders = (a[:seconds] for a in tape)
    start = furniture.start, None, None, None, None

    def scene(*args):
        room = chair_room.Room(furniture, seed, layout)
        if seconds == deadline.FINISH:
            early_trial.extend(room)
        room.old_echo = True
        sector_blocks.inject(room, stream, {"block": sectors})
        return room

    options = dict(tape=orders, delays=delay, estimate=estimate)
    if scans is None:
        scans = dict.fromkeys(product([layout], arms))
    batch = watch_trial.run((directory, folder, seed), cells=[("current", layout)], room_type=scene,
                            sample=lambda *_: start, arms=arms, scans=scans,
                            limit=seconds, dispatch_type=partial(command_feedback.Dispatch, **options), observe=observe)
    rows = {r["arm"]: blank_turn_trial.strings(r) for r in batch}
    tracks, records = watch_audit.replay(
        folder, (grid.CONDITION, layout, seed), "current", rows, start, ages, None,
        tape=sectors if stream == "block" else None, old_echo=True, limit=seconds, room_type=scene,
        check_clock=partial(feedback_audit.verify, **options), check_boundary=chair_room.boundary,
        check_route=check_route)
    for r in records:
        rows[r["arm"]].update(blank_turn_trial.strings(r))
    return rows, tracks


def describe(row, track, reference, *, prefix=None):
    from robot import echo_clock, feedback_audit

    first = (prefix or feedback_audit.prefix)(reference, track)
    request = first["first_request"]
    due = None if request is None else int(track["queue"][request // echo_clock.HZ - 1, 1])
    load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
    return dict(row, digest=blank_turn_trial.digest(track), physical=base.physical(track),
                any_load=int(load), any_clean=int(load and not int(row["touch"])), first_due=due, **first)


def run(job):
    directory, seed = job
    base.calibrated(directory)
    from robot import chair_room

    tape = clocks(directory, seed)
    results = []
    with TemporaryDirectory() as tmp:
        for layout in chair_room.LAYOUTS:
            furniture = chair_room.Furniture(seed, layout)
            straight, bypass = furniture.gaps()
            scene, noise = inputs(furniture, seed, layout, tape)
            for stream, delay in product(STREAMS, command_feedback.DELAYS):
                control = {}
                for estimate, arms in VARIANTS.items():
                    execute = partial(simulate, directory, Path(tmp), seed, layout, stream, delay, estimate,
                                      furniture=furniture, tape=tape)
                    short, tracks = execute(arms, deadline.SHORT)
                    extend = [a for a in arms if phase_trial.source(short[a]) == "long"]
                    if extend:
                        final, full = execute(extend, deadline.FINISH)
                    for arm in arms:
                        info = dict(layout_hash=scene, noise_hash=noise, straight=straight, bypass=bypass,
                                    stream=stream, delays=delay, estimate=estimate)
                        r, tr = short[arm], tracks[arm]
                        if estimate == "copy":
                            control[arm] = tr, full[arm] if arm in extend else tr
                        before, after = control[arm]
                        record = describe(r, tr, before)
                        results.append(dict(record, **info, budget="short", original=""))
                        if arm in extend:
                            deadline.extension(r, final[arm], tr, full[arm])
                            longer = describe(final[arm], full[arm], after)
                            results.append(dict(longer, **info, budget="finish", original=record["digest"]))
                        elif before is not after:
                            describe(r, tr, after)
    return results


def check(rows, seed, variants=VARIANTS, *, delays=command_feedback.DELAYS):
    from robot import chair_room

    expected = {(layout, stream, delay, e, arm)
                for layout, stream, delay in product(chair_room.LAYOUTS, STREAMS, delays)
                for e, arms in variants.items() for arm in arms}
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("layout", "stream", "delays", "estimate", "arm"))
        group = groups.setdefault(key, {})
        if int(r["seed"]) != seed or r["budget"] in group:
            raise ValueError(f"wrong seed or duplicate motion: {seed} {key}")
        group[r["budget"]] = r
    if groups.keys() != expected or len({r["noise_hash"] for r in rows}) != 1:
        raise ValueError(f"incomplete or unpaired triple: {seed}")
    for key, group in groups.items():
        short = group["short"]
        extend = phase_trial.source(short) == "long"
        if group.keys() != (set(BUDGETS) if extend else {"short"}) or short["original"]:
            raise ValueError(f"wrong continuation: {seed} {key}")
        if extend:
            final = group["finish"]
            if (final["original"] != short["digest"] or final["mark_tick"] != short["mark_tick"]
                    or int(final["ticks"]) < int(short["ticks"])):
                raise ValueError(f"unmatched extension: {seed} {key}")
        else:
            group["finish"] = short
    return groups


def main(directory, out, seeds, workers, *, execute=run, validate=check):
    base.calibrated(directory)
    from robot import guard_report
    from robot.mat_replay import write
    from spider import memory_map

    print("compiled origin", memory_map.cell(0., 0.), "workers", workers, flush=True)
    start = monotonic()
    out.mkdir(parents=True, exist_ok=True)
    paths = {out / f"part-{seed}.tsv": seed for seed in seeds}
    missing = {p: s for p, s in paths.items() if not p.exists()}
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(execute, ((directory, s) for s in missing.values()))
        for i, (path, seed) in enumerate(paths.items(), 1):
            if path in missing:
                write(path.with_suffix(".tmp"), next(jobs))
                path.with_suffix(".tmp").replace(path)
            rows = guard_report.read(path)
            validate(rows, seed)
            records.extend(rows)
            if i == 1 or not i % 4 or i == len(paths):
                print(i, "of", len(paths), "triples,", len(records), "motions,", round(monotonic() - start, 1),
                      "s", flush=True)
    write(out / "motions.tsv", records)


def selection(parser):
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    seeds = PILOT if args.pilot else SEEDS
    end = len(seeds) if args.count is None else args.first + args.count
    if not 0 <= args.first < end <= len(seeds) or args.workers < 1:
        parser.error("invalid scene range or worker count")
    return args, seeds[args.first:end]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args, seeds = selection(parser)
    main(args.directory, args.out, seeds, args.workers)
