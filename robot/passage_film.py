"""Exp346. Replay both observation clocks against the same moving disc and posts."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, passage_trial as trial, staged_film, staged_trial


def film(out, camera, echo, layout, seed, panels):
    rows = {(r["condition"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if r["layout"] == layout and int(r["seed"]) == seed}
    model = trial.scene(seed, f"{camera}-now-{echo}", layout).physics()
    parts = []
    for panel in panels:
        clock, arm = panel.split(":")
        condition = f"{camera}-{clock}-{echo}"
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            parts.append(staged_film.panel(model, z, rows[condition, arm], clock.title() + " / "))
    name = f"{camera}-{echo}-{layout}"
    leg_film.render(model, parts, out / f"exp346-{name}-{seed}.gif", "346", name, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("camera", choices=trial.CAMERAS)
    parser.add_argument("echo", choices=trial.wall_trial.ECHOES)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{t}:{a}" for t in trial.DELAYS for a in staged_trial.ARMS])
    args = parser.parse_args()
    film(args.out, args.camera, args.echo, args.layout, args.seed, args.panels)
