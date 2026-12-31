"""Exp397. Walk every exp360 option on each occupied flank of exp383."""
import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import clutter_trial, early_report, early_trial, flank_audit, flank_trial as gate
from robot import leg_trial, mirror_trial, sector_blocks


def keys(pilot=False):
    return (k for k in gate.keys(pilot) if not k[1].startswith("open-"))


def match(original, expanded):
    with np.load(original) as old, np.load(expanded) as new:
        arms = {k.split("_", 1)[0] for k in old.files}
        overlap = {k for k in new.files if k.split("_", 1)[0] in arms}
        if not arms.issuperset(early_trial.prior.CONTROLS) or overlap != set(old.files):
            raise ValueError(f"changed fields or missing controls: {original}")
        for k in old.files:
            np.testing.assert_array_equal(new[k], old[k], err_msg=f"{original.name} {k}", strict=True)
        return ",".join(sorted(arms)), len(overlap)


def walk(directory, out, key, *, archive=None, draw=gate.draw):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    scene = partial(gate.scene, directory=directory, sample=draw)
    rows = early_trial.run((directory, out, key), make_scene=scene, reference=None)
    write(out / "returns.tsv", rows)
    group = early_report.index(out, schedule=lambda: [key], draw=draw)[key]
    frames = sector_blocks.sequences(directory, key[2], gate.SECONDS)["block"]
    _, audit, history = flank_audit.check((directory, out, key, (group, frames)), draw=draw)
    path = out / mirror_trial.filename(key)
    if archive is not None:
        arms, arrays = match(archive / path.name, path)
        digest = sha256(path.read_bytes()).hexdigest()
        for r in audit:
            ref = r["arm"] == "spinhold"
            r.update(old_arms=arms if ref else None, old_arrays=arrays if ref else None,
                     motion_sha256=digest if ref else None)
    return rows, audit, history


def run(job, *, archive):
    directory, key = job
    with TemporaryDirectory() as tmp:
        return walk(directory, Path(tmp), key, archive=archive)


def main(directory, archive, out, workers, pilot):
    leg_trial.controller(directory)
    flank_audit.donors(directory, archive, pilot)
    clutter_trial.batches(directory, out, workers, list(keys(pilot)), execute=partial(run, archive=archive),
                          sample=gate.draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("archive", type=Path, help="exp383 including the original motions")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.archive, args.out, args.workers, args.pilot)
