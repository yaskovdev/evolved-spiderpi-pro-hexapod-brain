"""Exp358. Separate the distance to the boundary from the availability of its echo."""
from itertools import product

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
    facing, passage, cell = name.split("-", 2)
    if layout(seed, cell) != name:
        raise ValueError((seed, name))
    start, posts, mask, ghost = passage_trial.placement(seed, f"{facing}-{passage}")
    half = CANVAS if cell.startswith("large-") else start["dx"] + .5
    return dict(start, half=half, canvas=CANVAS, mute=cell.endswith("-mute")), posts, mask, ghost


def scene(key):
    from spider import forage2d

    condition, name, seed = key
    room = width_pair_trial.scene(seed, "drag-" + condition.split("-")[-1], name, sample=draw)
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
