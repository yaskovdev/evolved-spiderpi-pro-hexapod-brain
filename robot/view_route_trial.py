"""Exp429. Establish the six controls and the permitted search actions on fresh paired draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from robot import blank_turn_trial as prior, early_report, early_trial, flank_audit, flank_trial as gate
from robot import leg_trial, mirror_trial, sector_blocks

SEEDS = range(4290000, 4290128)
PILOT = range(4299000, 4299002)
ROOMS = ("gate", "centre")
FLANKS = ("left", "right")


def starts(seeds, *, rooms=ROOMS):
    for seed, room, stream, flank in product(seeds, rooms, gate.STREAMS, FLANKS):
        yield room, (early_trial.CONDITION, f"{flank}-{stream}", seed)


def draw(room, seed, layout, *, population=SEEDS, pilot=PILOT):
    flank, stream = layout.split("-")
    if (seed not in population and seed not in pilot or room not in ROOMS
            or flank not in gate.ROOMS or stream not in gate.STREAMS):
        raise ValueError((room, seed, layout))
    start, posts, mask, ghost = gate.gate(seed, flank)
    if room == "centre":
        posts = ((posts[0][0], 0.), *posts[1:])
    return start, posts, mask, ghost


def scene(directory, room, *, sample=draw):
    return partial(gate.scene, directory=directory, sample=partial(sample, room))


def fingerprint(history):
    # Match the equality used by post_pair_report.same_inputs, including signed zero and absent targets.
    arrays = {}
    for name, x in zip(("signal", "decision", "action"), history, strict=True):
        x = x.copy()
        x[x == 0.] = 0.
        x[np.isnan(x)] = np.nan
        arrays[name] = x
    return prior.digest(arrays)


def delivered(track, tick):
    from robot import search_menu_prefix

    full = track["signal"], track["decision"], track["action"]
    return search_menu_prefix.prefix(full, tick)


def offers(make, track):
    from robot import blank_turn_audit, branch_audit, return_body, return_walk, search_menu, search_menu_prefix

    hz = return_body.HZ
    end = min((len(track["action"]) - 1) // hz, len(track["decision"])) * hz
    checks = list(search_menu_prefix.opportunities(delivered(track, end)))
    fork = blank_turn_audit.fork(track)
    if (checks[0]["tick"] if checks else None) != (fork[0] if fork else None):
        raise ValueError("different first blank turn")
    if checks:
        last = min(end, checks[-1]["tick"] + hz)
        scan = search_menu.Scan(return_walk.SPEEDS, "turn")
        branch_audit.replay_scan(make, delivered(track, last), scan)
        search_menu_prefix.compare(scan, checks)
    for check in checks:
        tick = check["tick"]
        check["prefix"] = fingerprint(delivered(track, tick))
        check["turn"] = float(track["action"][tick, 0])
        if not check["turn"]:
            raise ValueError("not an unstepped turn")
    return checks


def controls(directory, room, key, *, sample=draw):
    make = leg_trial.controller(directory)
    from robot.mat_replay import write

    make_scene = scene(directory, room, sample=sample)
    sample = partial(sample, room)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        rows = early_trial.run((directory, out, key), make_scene=make_scene, reference=None, alternatives=False)
        write(out / "returns.tsv", rows)
        group = early_report.index(out, schedule=lambda: [key], draw=sample, alternatives=lambda k: False)[key]
        frames = sector_blocks.sequences(directory, key[2], gate.SECONDS)["block"]
        _, audits, _ = flank_audit.check((directory, out, key, (group, frames)), draw=sample)
        results = []
        with np.load(out / mirror_trial.filename(key)) as z:
            for audit in audits:
                arm = audit["arm"]
                track = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(arm + "_")}
                if arm == "spinhold":
                    checks = offers(make, track)
                results.append(dict(room=room, **group[arm], digest=prior.digest(track),
                                    walking_ms=int(audit["walking_ms"]), lowering_ms=int(audit["lowering_ms"])))
    return results, checks


def part(job, *, folder, execute):
    directory, room, key, *extra = job
    name = "-".join((room, key[1], str(key[2]), *extra[:1]))
    path = folder / f"{name}.json"
    if not path.exists():
        result = execute(*job)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, default=lambda x: x.item(), allow_nan=False))
        tmp.replace(path)
    return json.loads(path.read_text())


def batches(out, jobs, execute, workers, name):
    parts = out / name
    parts.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(partial(part, folder=parts, execute=execute), jobs)
        for i, (job, result) in enumerate(zip(jobs, results, strict=True), 1):
            yield job, result
            if i % 16 == 0 or i == len(jobs):
                print(name, i, "of", len(jobs), "checked in", round(monotonic() - start, 1), "s", flush=True)


def survey(directory, out, seeds, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    if not (out / "blocks.tsv").exists():
        write(out / "blocks.tsv", list(gate.manifest(directory, False, seeds=seeds)))
    flank_audit.donors(directory, out, False, seeds=seeds)
    jobs = [(directory, room, key) for room, key in starts(seeds)]
    rows, checks = [], []
    for (_, room, key), (batch, offers) in batches(out, jobs, controls, workers, "controls"):
        if [r["arm"] for r in batch] != list(early_trial.prior.CONTROLS):
            raise ValueError("missing control")
        rows.extend(batch)
        checks.extend(dict(room=room, condition=key[0], layout=key[1], seed=key[2], **c) for c in offers)
    write(out / "controls.tsv", rows)
    if checks:
        write(out / "offers.tsv", checks)


def arguments(description, *, population=SEEDS, pilot=PILOT):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp420 and exp421")
    parser.add_argument("out", type=Path, help="one directory per shard")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--first", type=int, default=population.start)
    parser.add_argument("--count", type=int, default=len(population))
    args = parser.parse_args()
    seeds = pilot if args.pilot else range(args.first, args.first + args.count)
    if not seeds or not args.pilot and (seeds[0] not in population or seeds[-1] not in population):
        parser.error("draws outside the registered set")
    return args.directory, args.out, seeds, args.workers


if __name__ == "__main__":
    survey(*arguments(__doc__))
