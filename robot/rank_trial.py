"""Exp360. Walk the same menu on scattered training posts and on held-out chairs and gates."""
import argparse
from functools import lru_cache, partial
import math
from pathlib import Path

import numpy as np

from robot import early_audit, early_report, early_trial, enclosure_trial, leg_trial, omit_trial, width_pair_trial

TRAIN, TEST, PILOT = 3600000, 3604096, 3608192
SPLITS = dict(train=range(TRAIN, TRAIN + 2048), test=range(TEST, TEST + 256), pilot=range(PILOT, PILOT + 6))


def design(seed):
    if seed in SPLITS["train"]:
        i = seed - TRAIN
        return "scatter", i // 4 % 2, 1 + i // 8 % 4, (omit_trial.MODES[i % 4],)
    if seed in SPLITS["test"]:
        i = seed - TEST
        return ("chair", "gate")[i // 2 % 2], i % 2, None, omit_trial.MODES
    if seed in SPLITS["pilot"]:
        i = seed - PILOT
        shape = "scatter" if i < 4 else ("chair", "gate")[i - 4]
        return shape, i % 2, i + 1, (omit_trial.MODES[i % 4],)
    raise ValueError(seed)


def keys(split):
    for seed in SPLITS[split]:
        shape, away, _, modes = design(seed)
        layout = ("away-" if away else "ahead-") + shape
        for mode in modes:
            yield "view-mid-" + mode, layout, seed


def furniture(rng, distance, shape, count):
    side = rng.choice([-1., 1.])
    if shape == "scatter":
        x = distance * rng.uniform(.34, .82, count)
        y = rng.uniform(-.85, .85, count)
        y[0] = side * rng.uniform(.14, .32)
        return np.column_stack((x, y))
    x, y = distance * rng.uniform(.42, .48), rng.uniform(.15, .32)
    if shape == "gate":
        return np.array([(x, side * y), (x + rng.uniform(.05, .20), side * (y - rng.uniform(.60, .85)))])
    depth, width = rng.uniform([.28, .35], [.39, .48])
    theta = rng.choice([-1., 1.]) * math.radians(rng.uniform(6., 20.))
    c, s = math.cos(theta), math.sin(theta)
    feet = np.array([(0., 0.), (depth, 0.), (0., width), (depth, width)])
    return (feet @ np.array([[c, s], [-s, c]]) + [x, y]) * [1., side]


@lru_cache(maxsize=64)
def draw(seed, layout):
    shape, away, count, _ = design(seed)
    if layout != ("away-" if away else "ahead-") + shape:
        raise ValueError((seed, layout))
    rng = np.random.default_rng([seed, 360])
    distance, heading, half = rng.uniform([1.05, -20., 1.8], [1.50, 20., 3.])
    if away:
        heading += rng.choice([80., -80., 150., -150.])
    for _ in range(1000):
        posts = furniture(rng, distance, shape, count)
        a, b = np.triu_indices(len(posts), 1)
        if (np.all(np.linalg.norm(posts, axis=1) >= .38)
                and np.all(np.linalg.norm(posts - [distance, 0.], axis=1) >= .28)
                and np.all(np.linalg.norm(posts[a] - posts[b], axis=1) >= .14)):
            break
    else:
        raise ValueError(f"could not furnish {seed}")
    start = dict(dx=distance, dy=0., heading=heading, walk=str(seed), half=half, canvas=enclosure_trial.CANVAS)
    mask = rng.random(len(posts)) < .5
    mask.flags.writeable = False
    return start, tuple(map(tuple, posts)), mask, rng.random() < .5


def scene(key, *, sample=draw):
    from spider import forage2d

    condition, layout, seed = key
    start, _, _, _ = sample(seed, layout)
    room = width_pair_trial.scene(seed, "drag-" + condition.split("-")[-1], layout, sample=sample)
    room.half[0] = room.body.half[0] = start["half"]
    room.camera = forage2d.CameraErrors([seed], np.array([start["canvas"]]))
    return early_trial.extend(room)


def run(job):
    return early_trial.run(job, make_scene=scene, reference=None)


def check(job):
    return early_audit.check(job, draw=draw, reference=None, crossing_test=None, record_change=True)


def index(out, split):
    return early_report.index(out, schedule=partial(keys, split), draw=draw)


def main(directory, out, split, workers, audit):
    leg_trial.controller(directory)
    if audit:
        early_audit.audit(directory, out, index(out, split), workers, verify=check)
    else:
        if (out / "returns.tsv").exists() or any(out.glob("view-*.npz")):
            raise ValueError("use a fresh output directory")
        early_trial.main(directory, out, workers, schedule=partial(keys, split), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.split, args.workers, args.audit)
