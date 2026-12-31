"""Exp390. Walk fresh gates, with the old and the three retrained route selectors in the loop."""
import argparse
from functools import lru_cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import clutter_trial, early_report, flank_audit, flank_trial as gate, leg_trial, mirror_trial, sector_blocks

SEEDS, PILOT = range(3900000, 3900256), range(3909000, 3909002)
METHODS = clutter_trial.FITS
ARMS = (*gate.early_trial.prior.CONTROLS, *gate.WIDE, *METHODS)
routes = partial(gate.routes, methods=METHODS)
selected = partial(gate.selected, methods=METHODS)


def keys(pilot=False):
    for seed, mode, room, stream in product(PILOT if pilot else SEEDS, gate.MODES, gate.ROOMS, gate.STREAMS):
        yield f"view-mid-{mode}", f"{room}-{stream}", seed


@lru_cache(maxsize=64)
def draw(seed, layout):
    room, stream = layout.split("-")
    if room not in gate.ROOMS or stream not in gate.STREAMS or seed not in SEEDS and seed not in PILOT:
        raise ValueError((seed, layout))
    return gate.gate(seed, room)


def index(out, pilot):
    return early_report.index(out, schedule=partial(keys, pilot), draw=draw, routes=routes)


def walk(directory, out, key):
    leg_trial.controller(directory)
    from robot import clutter_fit
    from robot.mat_replay import write

    rows = gate.run((directory, out, key), sample=draw, methods=METHODS, models=clutter_fit.predictors)
    write(out / "returns.tsv", rows)
    group = early_report.index(out, schedule=lambda: [key], draw=draw, routes=routes)[key]
    frames = sector_blocks.sequences(directory, key[2], gate.SECONDS)["block"]
    _, audit, history = flank_audit.check((directory, out, key, (group, frames)), draw=draw)
    digest = sha256((out / mirror_trial.filename(key)).read_bytes()).hexdigest()
    for r in audit:
        r["motion_sha256"] = digest if r["arm"] == "spinhold" else None
    return rows, audit, history


def run(job):
    directory, key = job
    with TemporaryDirectory() as tmp:
        return walk(directory, Path(tmp), key)


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot import clutter_fit
    from robot.mat_replay import write

    clutter_fit.predictors(directory.parent)
    out.mkdir(parents=True, exist_ok=True)
    seeds = PILOT if pilot else SEEDS
    if not (out / "blocks.tsv").exists():
        write(out / "blocks.tsv", list(gate.manifest(directory, pilot, seeds=seeds)))
    flank_audit.donors(directory, out, pilot, seeds=seeds)
    clutter_trial.batches(directory, out, workers, list(keys(pilot)), execute=run, sample=draw, routes=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and the frozen exp390 fits")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
