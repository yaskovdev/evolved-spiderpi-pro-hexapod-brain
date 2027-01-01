"""Exp368. Show the watch in the replay only. The rectangle is not furniture."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from robot import apartment, guard_report, leg_film, staged_film, watch_trial as trial


def overlay(room):
    spec = room.spec()
    centre = room.bounds.mean(axis=0)
    half = np.diff(room.bounds, axis=0)[0] / 2
    for axis in (0, 1):
        size = [*half, .0005]
        size[axis] = .004
        for side in room.bounds:
            pos = [*centre, .001]
            pos[axis] = side[axis]
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, contype=0,
                                    conaffinity=0, rgba=[1., .72, .15, 1.])
    return spec.compile()


def film(directory, out, seed, clock, arms):
    start, disc, scale, _, _ = trial.inputs(directory, seed)
    condition = f"view-{clock}-ordinary"
    rows = {(r["layout"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if r["condition"] == condition and int(r["seed"]) == seed}
    models = {w: overlay(apartment.Apartment(start, disc, scale, seed, w, "ordinary")) for w in trial.WATCHES}
    parts = []
    for a in arms:
        for w in trial.WATCHES:
            with np.load(out / f"{condition}-{w}-{seed}.npz") as z:
                part = staged_film.panel(models[w], z, rows[w, a], w.title() + "   |   ")
            part[0].pop("mark_tick")
            parts.append(part)
    path = out / f"exp368-{clock}-{seed}.gif"
    leg_film.render(models["patch"], parts, path, "368", f"{clock.title()}   |   {seed}", start["walk"],
                    prior=True, layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("clock", choices=trial.CLOCKS)
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.clock, args.arms)
