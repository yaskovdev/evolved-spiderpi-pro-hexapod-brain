"""Exp346. Deliver the previous step's image at the usual decision, without delaying sonar or motion."""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import leg_trial, staged_trial, wall_trial, width_pair_trial

FIRST, COUNT = 3460000, 64
LAYOUTS = ("flare", "pinch")
CAMERAS = ("independent", "view")
DELAYS = dict(now=0, lag=12)
CONTROLS = (("view-drag-ordinary", "ahead-bench"), ("independent-drag-ordinary", "away-gap"),
            ("view-mu34-ordinary", "away-bench"), ("independent-mu34-silent", "ahead-gap"))


def batches():
    settings = product(CAMERAS, wall_trial.ECHOES, staged_trial.FACING, LAYOUTS, DELAYS)
    for camera, echo, facing, layout, clock in settings:
        yield f"{camera}-{clock}-{echo}", f"{facing}-{layout}", FIRST, COUNT


def draw(seed, layout):
    if not FIRST <= seed < FIRST + COUNT:
        raise ValueError((seed, layout))
    return placement(seed, layout)


def placement(seed, layout):
    facing, passage = layout.split("-")
    if facing not in staged_trial.FACING or passage not in LAYOUTS:
        raise ValueError((seed, layout))
    rng = np.random.default_rng([seed, 346])
    distance, yaw = rng.uniform([1.05, -20.], [1.50, 20.])
    if facing == "away":
        yaw += (80, -80, 150, -150)[seed % 4]
    side = rng.choice([-1., 1.])
    u, offset, span, turn, shift, gap = rng.uniform([.41, .15, .27, .04, .05, .65], [.48, .32, .36, .10, .15, .87])
    delta = turn if passage == "flare" else -turn
    posts = []
    for x, y, sign in ((u * distance, offset, side), (u * distance + shift, gap - offset, -side)):
        posts.extend(((x, sign * y), (x + span, sign * max(.15, y + delta))))
    start = dict(dx=distance, dy=0., heading=yaw, walk=str(seed))
    return start, posts, rng.random(4) < .5, rng.random() < .5


def scene(seed, condition, layout):
    _, clock, echo = condition.split("-")
    room = width_pair_trial.scene(seed, f"drag-{echo}", layout, sample=draw)
    room.camera_delay = DELAYS[clock]
    return room


def run(job):
    leg_trial.controller(job[0])
    from robot.centre_error import Report

    return staged_trial.run(job, measurement=partial(Report, model="nearby"), make_scene=scene)


def reproduce(directory, old, selected, first, execute):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    reference = {(r["condition"], r["layout"], int(r["seed"]), r["arm"]): r
                 for r in guard_report.read(old / "returns.tsv")}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        for seed, (condition, layout) in enumerate(selected, first):
            job = directory, out, dict(walk=str(seed)), seed, condition, layout
            rows = execute(job)
            write(out / "returns.tsv", rows)
            for r in guard_report.read(out / "returns.tsv"):
                if r != reference[condition, layout, seed, r["arm"]]:
                    raise ValueError(f"changed control outcome: {seed} {r['arm']}")
            name = f"{condition}-{layout}-{seed}.npz"
            with np.load(old / name) as prior, np.load(out / name) as current:
                for k in prior.files:
                    np.testing.assert_array_equal(current[k], prior[k], err_msg=f"{name} {k}")
            print(name, len(rows), "motions reproduced", flush=True)


def controls(directory, old):
    leg_trial.controller(directory)
    from robot.centre_error import Report

    execute = partial(staged_trial.run, measurement=partial(Report, model="fresh"))
    reproduce(directory, old, CONTROLS, staged_trial.FIRST, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--controls", action="store_true", help="reproduce four exp341 starts from OUT and stop")
    args = parser.parse_args()
    if args.controls:
        controls(args.directory, args.out)
    else:
        staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
