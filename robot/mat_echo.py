"""Exp313. Can the low edge of a beam explain short ranges on a separate set of taped mat placements?

    python -m robot.mat_echo runs/exp313
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from robot import echo_clock, return_body
from robot.echo_room import TOL
from robot.mat_replay import write
from spider import landing, model, world2d

TOP = .003
HEIGHTS = (model.STAND_HEIGHT + .01, .08, .13)
ANGLES = (8, 16)


def placement(name):
    """Green disc centre relative to the sonar face. Positive left."""
    _, first, side, *_ = name.split("-")
    if first.startswith("c"):
        return float(first[1:]), 0.
    return float(first[1:]), float(side[1:]) * {"l": 1, "r": -1}[side[0]]


def scene(x, y):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0., 0., .1], group=1)
    spec.worldbody.add_geom(name="mat", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, TOP / 2],
                            size=[landing.DISC, TOP / 2, 0.], group=2)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def slant(distance, height):
    return math.hypot(distance - landing.DISC, height - TOP)


def predictions(m, d, height, degrees):
    """Unit reflectivity or none, not independent chances of hearing each ray."""
    alpha = math.radians(degrees)
    source = np.array([0., 0., height])
    horizontal = return_body.ray_echo(m, d, source, (1., 0., 0.))
    bottom = np.array([math.cos(alpha), 0., -math.sin(alpha)])
    floor = mujoco.mj_ray(m, d, source, bottom, np.array([0, 1, 0, 0, 0, 0], np.uint8), 1, -1, None)
    x, y = d.geom("mat").xpos[:2]
    az = math.atan2(y, x)
    down = math.atan2(height - TOP, math.hypot(x, y) - landing.DISC)
    edge = world2d.SONAR_MAX
    if max(abs(az), down) <= alpha:
        # Aim just inside the top corner so rounding cannot slip a grazing ray over the disc.
        s, c = math.sin(down + 1e-9), math.cos(down + 1e-9)
        ray = np.array([c * math.cos(az), c * math.sin(az), -s])
        edge = mujoco.mj_ray(m, d, source, ray, np.array([0, 0, 1, 0, 0, 0], np.uint8), 1, -1, None)
        if not math.isclose(edge, slant(math.hypot(x, y), height), abs_tol=1e-7):
            raise ValueError("ray missed the rim")
    return dict(horizontal=horizontal, edge=edge, floor=floor, both=min(edge, floor))


def short(ranges):
    return (ranges > 0.) & (ranges < .6)


def describe(ranges):
    below = short(ranges)
    longest = max((sum(group) for hit, group in itertools.groupby(below) if hit), default=0)
    usable = (ranges > 0.) & (ranges < world2d.SONAR_MAX)
    return dict(n=len(ranges), unavailable=int((~usable).sum()), short=int(below.sum()), burst=int(longest >= 3),
                longest=longest, median=np.median(ranges[usable]) if usable.any() else None)


def recordings():
    for folder, prefix, count in (("disc-20261227", "disc", 22), ("mat-20261224", "mat", 18)):
        files = sorted((echo_clock.CAPTURES / folder).glob(f"{prefix}-*.npz"))
        if len(files) != count:
            raise ValueError(f"expected {count} recordings in {folder}")
        for path in files:
            with np.load(path) as z:
                log = json.loads(str(z["meta"]))["log"]
            if len(log) != 100 or any(any(r[5]) or (k % echo_clock.EVERY and r[4] is not None)
                                      for k, r in enumerate(log)):
                raise ValueError(f"expected four seconds of treading in {path}")
            samples = log[::echo_clock.EVERY]
            key = dict(material=prefix, walk=path.stem, near=int(path.stem.startswith(f"{prefix}-c0.5-")))
            yield key, np.array([r[0] for r in samples]), np.array([r[4] for r in samples], float)


def comparison(key, ranges):
    x, y = placement(key["walk"])
    m, d = scene(x, y)
    for h in HEIGHTS:
        for angle in ANGLES:
            for kind, prediction in predictions(m, d, h, angle).items():
                alarm = 0. < prediction < .60
                yield dict(**key, x=x, y=y, height=h, degrees=angle, model=kind, predicted=prediction,
                           alarm=int(alarm), n=len(ranges), wrong=int(np.count_nonzero(short(ranges) != alarm)))


def balanced(rows):
    for height, angle, kind in dict.fromkeys((r["height"], r["degrees"], r["model"]) for r in rows):
        part = [r for r in rows if (r["height"], r["degrees"], r["model"]) == (height, angle, kind)]
        rates = {}
        for near, name in ((1, "near"), (0, "other")):
            group = [r for r in part if r["near"] == near]
            n = sum(r["n"] for r in group)
            rates[f"{name}_short"] = sum(r["n"] * r["alarm"] for r in group) / n
            rates[f"{name}_error"] = sum(r["wrong"] for r in group) / n
        yield dict(height=height, degrees=angle, model=kind, **rates,
                   balanced=(rates["near_error"] + rates["other_error"]) / 2)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    samples, trials, models, fits = [], [], [], []
    for key, times, ranges in recordings():
        samples.extend(dict(**key, time=t, echo=r) for t, r in zip(times, ranges, strict=True))
        trials.append(dict(**key, **describe(ranges)))
        if key["material"] != "disc":
            continue
        models.extend(comparison(key, ranges))
        if key["walk"].rsplit("-", 1)[0] in ("disc-c0.5", "disc-c1.0", "disc-c1.5"):
            distance, _ = placement(key["walk"])
            for h in HEIGHTS:
                expected = slant(distance, h)
                fits.append(dict(**key, height=h, distance=distance, slant=expected,
                                 matches=np.count_nonzero(abs(ranges - expected) <= TOL),
                                 frozen=np.count_nonzero(abs(ranges - slant(.5, h)) <= TOL)))
    for name, rows in (("samples", samples), ("trials", trials), ("models", models), ("fits", fits),
                       ("summary", list(balanced(models)))):
        write(out / f"{name}.tsv", rows)
    for material in ("disc", "mat"):
        for near in (1, 0):
            group = [r for r in trials if (r["material"], r["near"]) == (material, near)]
            print(material, "near" if near else "other", len(group), "trials",
                  {k: sum(r[k] for r in group) for k in ("n", "unavailable", "short", "burst")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
