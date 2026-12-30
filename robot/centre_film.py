"""Exp343. Replay the same measured start under different centre-error models."""
import argparse
from pathlib import Path

import numpy as np

from robot import centre_error, guard_report, leg_film, leg_trial, staged_film, staged_trial, view_persistence


def film(directory, out, camera, seed, panels):
    rows = {(r["condition"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if int(r["seed"]) == seed}
    walk = rows[f"{camera}-fresh-ordinary", "region"]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    model = leg_film.scene(directory, start, seed, "patch", "ordinary")
    parts = []
    for panel in panels:
        error, arm = panel.split(":")
        condition = f"{camera}-{error}-ordinary"
        with np.load(out / f"{condition}-patch-{seed}.npz") as z:
            parts.append(staged_film.panel(model, z, rows[condition, arm], error.title() + " / "))
    key = f"{camera}-patch-{seed}"
    leg_film.render(model, parts, out / f"exp343-{key}.gif", "343", key, walk, prior=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("camera", choices=view_persistence.MODELS)
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{m}:{a}" for m in centre_error.MODELS for a in staged_trial.ARMS])
    args = parser.parse_args()
    film(args.directory, args.out, args.camera, args.seed, args.panels)
