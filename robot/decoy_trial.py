"""Exp374. Swap a real and a camera-only post without moving the two reported locations."""
import argparse
from functools import lru_cache, partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import early_audit, early_report, early_trial as prior, enclosure_trial, leg_trial
from robot.frozen_sweep_trial import CONTROLS

FIRST, COUNT, PILOT = 3740000, 128, range(3749000, 3749002)
MODES = ("ordinary", "silent")
SIDES = ("left", "right")
STREAMS = ("true", "twin", "false", "neither")


def keys(pilot=False):
    seeds = PILOT if pilot else range(FIRST, FIRST + COUNT)
    for seed, mode, side, stream in product(seeds, MODES, SIDES, STREAMS):
        yield f"view-mid-{mode}", f"{side}-{stream}", seed


@lru_cache(maxsize=128)
def draw(seed, layout):
    side, stream = layout.split("-")
    if stream not in STREAMS or not (seed in PILOT or FIRST <= seed < FIRST + COUNT):
        raise ValueError((seed, layout))
    rng = np.random.default_rng([seed, 374])
    distance, heading, half = rng.uniform([1.05, -20., 1.8], [1.50, 20., 3.])
    if seed % 2:
        heading += rng.choice([-150., -80., 80., 150.])
    posts = tuple((distance * rng.uniform(.40, .65), sign * rng.uniform(.14, .32)) for sign in (1, -1))
    real = SIDES.index(side)
    start = dict(dx=distance, dy=0., heading=heading, walk=str(seed), half=half,
                 canvas=enclosure_trial.CANVAS, sector_posts=posts)
    mask = np.ones(2, bool)
    if stream in ("true", "twin"):
        mask[real] = False
    if stream in ("false", "twin"):
        mask[1 - real] = False
    mask.flags.writeable = False
    return start, (posts[real],), mask, rng.random() < .5


def scene(key, *, original=False):
    from robot import decoy_room, return_body
    from spider import forage2d

    condition, layout, seed = key
    mode = condition.removeprefix("view-mid-")
    if mode not in MODES:
        raise ValueError(key)
    start, posts, mask, ghost = draw(seed, layout)
    if original:
        if layout.split("-")[1] not in ("true", "neither"):
            raise ValueError("not a one-post view")
        mask = np.array([mask.all()])
    cls = return_body.Room if original else decoy_room.Room
    room = cls(start, seed, layout, mode, posts=posts)
    room.ghost[:] = ghost
    room.hidden[:] = mask.all()
    room.missed_posts = mask[None]
    room.half[0] = room.body.half[0] = start["half"]
    room.camera = forage2d.CameraErrors([seed], np.array([start["canvas"]]))
    return prior.extend(room)


def alternatives(key):
    return key[1].endswith("-twin")


def run(job):
    directory, out, key = job
    rows = prior.run(job, make_scene=scene, reference=None, alternatives=alternatives(key))
    if key[2] in PILOT and key[1].endswith(("-true", "-neither")):
        from robot import mirror_trial

        with TemporaryDirectory() as tmp:
            old = prior.run((directory, Path(tmp), key), make_scene=partial(scene, original=True),
                            reference=None, alternatives=False)
            for a, b in zip(rows, old, strict=True):
                if any(str(a[k]) != str(b[k]) for k in b if k != "masked"):
                    raise ValueError(f"changed pilot outcome: {key} {a['arm']}")
            name = mirror_trial.filename(key)
            with np.load(out / name) as new, np.load(Path(tmp) / name) as ref:
                if set(new.files) != set(ref.files):
                    raise ValueError("different pilot trace fields")
                for k in ref.files:
                    np.testing.assert_array_equal(new[k], ref[k], err_msg=f"{key} {k}")
    return rows


def check(job):
    directory, _, key, _ = job
    leg_trial.controller(directory)
    _, posts, _, _ = draw(key[2], key[1])
    model = scene(key).physics()
    legs = [i for i in range(model.ngeom) if model.geom_group[i] == 2]
    if len(legs) != 1 or model.geom(legs[0]).name != "arena_leg0":
        raise ValueError(f"expected a single physical post: {key}")
    np.testing.assert_array_equal(model.geom_pos[legs, :2], posts)
    np.testing.assert_array_equal(model.geom_size[legs, :2], [[.025, .25]])
    return early_audit.check(job, draw=draw, reference=None, crossing_test=None, record_change=True)


def index(out, pilot=False):
    return early_report.index(out, schedule=partial(keys, pilot), draw=draw, alternatives=alternatives)


def main(directory, out, workers, pilot, audit):
    leg_trial.controller(directory)
    if audit:
        from robot import decoy_audit

        groups = index(out, pilot)
        early_audit.audit(directory, out, groups, workers, verify=check)
        decoy_audit.audit(directory, out, groups, workers)
    else:
        if (out / "returns.tsv").exists() or any(out.glob("view-*.npz")):
            raise ValueError("use a fresh output directory")
        prior.main(directory, out, workers, schedule=partial(keys, pilot), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot, args.audit)
