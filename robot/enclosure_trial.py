"""Exp358. Separate the distance to the boundary from the availability of its echo."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import frozen_sweep_trial as prior, omit_trial, passage_trial, width_pair_trial

FIRST, COUNT = 3580000, 256
CANVAS = 3.
CELLS = ("near-echo", "near-mute", "large-echo", "large-mute")


def layout(seed, cell):
    if not FIRST <= seed < FIRST + COUNT or cell not in CELLS:
        raise ValueError((seed, cell))
    return f"{prior.layout(prior.FIRST + seed - FIRST, False)}-{cell}"


def keys():
    for seed, mode, cell in product(range(FIRST, FIRST + COUNT), omit_trial.MODES, CELLS):
        yield f"view-mid-{mode}", layout(seed, cell), seed


def draw(seed, name):
    if seed < FIRST:
        return prior.draw(seed, name)
    cell = name.split("-", 2)[2]
    if layout(seed, cell) != name:
        raise ValueError((seed, name))
    return placement(seed, name)


def placement(seed, name):
    facing, passage, cell = name.split("-", 2)
    start, posts, mask, ghost = passage_trial.placement(seed, f"{facing}-{passage}")
    half = CANVAS if cell.startswith("large-") else start["dx"] + .5
    return dict(start, half=half, canvas=CANVAS, mute=cell.endswith("-mute")), posts, mask, ghost


def scene(key, *, sample=draw):
    from spider import forage2d

    condition, name, seed = key
    room = width_pair_trial.scene(seed, "drag-" + condition.split("-")[-1], name, sample=sample)
    if seed >= FIRST:
        if "-large-" in name:
            room.half[0] = room.body.half[0] = CANVAS
        # A field generated from the smaller room would also change the errors on the posts.
        room.camera = forage2d.CameraErrors([seed], np.array([CANVAS]))
    return room


def sounder(room, seconds):
    from robot import weak_post

    body = weak_post.Body(room, seconds)
    if room.layout.endswith("-mute"):
        body.groups[1] = 0
    return body


def run(job):
    return prior.run(job, make_scene=scene, body_type=sounder)


def frozen(reference, out):
    with np.load(reference / "training.npz") as old, np.load(out / "training.npz") as current:
        for k in old.files:
            np.testing.assert_array_equal(old[k], current[k])
    if (reference / "pilot.tsv").read_bytes() != (out / "pilot.tsv").read_bytes():
        raise ValueError("changed old Finish choices or motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside the exp356 inputs and pilot")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.pilot:
        prior.main(args.directory, args.out, 1, True, execute=run)
    frozen(args.directory.parent / "exp356", args.out)
    if not args.pilot:
        prior.main(args.directory, args.out, args.workers, False, schedule=keys, execute=run)
