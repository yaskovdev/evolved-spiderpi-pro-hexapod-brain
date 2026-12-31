"""Exp409. Move only the first post onto the line from the start to the mat."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import clutter_trial, flank_audit, flank_trial as gate, leg_trial, mirror_trial, shared_trial


def draw(seed, layout):
    start, posts, mask, ghost = gate.draw(seed, layout)
    return start, ((posts[0][0], 0.), *posts[1:]), mask, ghost


def walk(directory, out, key):
    rows, audit, history = shared_trial.walk(directory, out, key, draw=draw)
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
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    if not (out / "blocks.tsv").exists():
        write(out / "blocks.tsv", list(gate.manifest(directory, pilot)))
    flank_audit.donors(directory, out, pilot)
    clutter_trial.batches(directory, out, workers, list(shared_trial.keys(pilot)), execute=run, sample=draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("out", type=Path, help="exp409/centre, separate from exp397")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
