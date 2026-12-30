"""Exp344. Replay the measured start with and without the detector's first real observation."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, staged_film, staged_trial


def film(root, camera, error, seed, panels):
    key = f"{camera}-{error}-ordinary"
    paths = dict(reset=root / "exp343", linked=root / "exp344")
    rows = {(mode, r["arm"]): r for mode, out in paths.items() for r in guard_report.read(out / "returns.tsv")
            if r["condition"] == key and int(r["seed"]) == seed}
    walk = rows["reset", "region"]["walk"]
    start = next(s for s in leg_trial.starts(root / "exp297") if s["walk"] == walk)
    model = leg_film.scene(root / "exp297", start, seed, "patch", "ordinary")
    parts = []
    for panel in panels:
        mode, arm = panel.split(":")
        with np.load(paths[mode] / f"{key}-patch-{seed}.npz") as z:
            parts.append(staged_film.panel(model, z, rows[mode, arm], mode.title() + " / "))
    name = f"{camera}-{error}-{seed}"
    leg_film.render(model, parts, paths["linked"] / f"exp344-{name}.gif", "344", name, walk, prior=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("camera", choices=("view", "scene"))
    parser.add_argument("error", choices=("nearby", "fixed"))
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{m}:{a}" for m in ("reset", "linked") for a in staged_trial.ARMS])
    args = parser.parse_args()
    film(args.root, args.camera, args.error, args.seed, args.panels)
