"""Exp339. Show the applied fraction, including the return to full demand after a cut."""
import argparse
from pathlib import Path

import numpy as np

from robot import echo_clock, leg_film, leg_trial, speed_loop_report as report, speed_loop_trial as trial


def film(directory, patch, test, out, condition, layout, seed, arms):
    sets, _ = report.collect(patch, test, out, False)
    group, = [g for g in sets[condition, layout] if int(g["region"]["seed"]) == seed]
    walk = group["region"]["walk"]
    if layout == "patch":
        start = next(r for r in leg_trial.starts(directory) if r["walk"] == walk)
        model = leg_film.scene(directory, start, seed, layout, condition)
    else:
        model = trial.prior.scene(seed, condition, layout).physics()
    name = f"{condition}-{layout}-{seed}"
    panels = []
    for arm in arms:
        row = group[arm]
        source = row["arm"]
        changed = source in trial.RULES
        folder = out if changed else patch if layout == "patch" else test
        with np.load(folder / f"{name}.npz") as z:
            track = trial.trace(z, source, changed)
        np.testing.assert_allclose(track["initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
        label = {"base": "Region" if layout == "patch" else "Residual", "stock_sent": "Stock + Sent"}
        info = dict(row, label=label.get(arm, arm.title()), rules="")
        if arm in trial.RULES:
            fractions = np.ones(len(track["action"]))
            if changed:
                values = report.project(arm, track["demand"], track["signal"])
                fractions = np.repeat(values, echo_clock.EVERY)[:len(fractions)]
            info["retained"] = fractions
        panels.append((info, track["q"], track["action"], None))
    leg_film.render(model, panels, out / f"exp339-{name}.gif", "339", name, walk, prior=layout == "patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout", choices=(*trial.prior.LAYOUTS, "patch"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=report.ARMS)
    args = parser.parse_args()
    film(args.directory, args.patch, args.test, args.out, args.condition, args.layout, args.seed, args.arms)
