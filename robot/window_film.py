"""Exp369. Three interventions and the uninterrupted continuation of the same approach."""
import argparse
from pathlib import Path

import numpy as np

from robot import apartment, guard_report, leg_film, mirror_trial, region_report, staged_film, watch_film
from robot import watch_trial, window_audit, window_trial
from robot.echo_clock import HZ


def film(directory, prior, out, seed, arm):
    start, disc, scale, _, _ = watch_trial.inputs(directory, seed)
    event, = [r for r in guard_report.read(out / "opportunities.tsv") if int(r["seed"]) == seed and r["arm"] == arm]
    models = {w: watch_film.overlay(apartment.Apartment(start, disc, scale, seed, w, "ordinary"))
              for w in watch_trial.WATCHES}
    parts = []
    for delay in (0, *window_trial.DELAYS, "patch"):
        folder = prior if delay in (0, "patch") else out / str(delay)
        layout = "patch" if delay == "patch" else "pilot"
        key = window_audit.CONDITION, layout, seed
        row, = [r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key and r["arm"] == arm]
        name = "Patch" if layout == "patch" else f"Pilot +{delay / HZ:.2f} s"
        with np.load(folder / mirror_trial.filename(key)) as data:
            part = staged_film.panel(models[layout], data, row, prefix=name + "   |   ")
        info = part[0]
        info.pop("mark_tick")
        if layout == "pilot" and delay and event["inner_tick"]:
            tick = int(event["inner_tick"])
            info["delay"] = tick, tick + delay, "Stop pending"
        parts.append(part)
    path = out / f"exp369-{arm}-{seed}.gif"
    leg_film.render(models["patch"], parts, path, "369", str(seed), start["walk"], prior=True, layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("arm", choices=watch_trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.prior, args.out, args.seed, args.arm)
