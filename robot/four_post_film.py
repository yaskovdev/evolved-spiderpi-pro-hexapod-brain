"""Exp340. Show the scored path, its two offsets and even momentary loads on the mat."""
import argparse
from pathlib import Path

import numpy as np

from robot import four_post_trial as trial, guard_report, leg_film, leg_trial, region_report


def film(directory, out, condition, layout, seed, arms):
    key = f"{condition}-{layout}-{seed}"
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv")
            if region_report.key(r) == (condition, layout, seed)}
    walk = rows["region"]["walk"]
    if layout == "patch":
        start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
        model = leg_film.scene(directory, start, seed, layout, condition)
    else:
        model = trial.scene(seed, condition, layout).physics()
    panels = []
    with np.load(out / f"{key}.npz") as z:
        for arm in arms:
            row = rows.get(arm, rows["residual"])
            source = row["arm"]
            np.testing.assert_allclose(z[f"{source}_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            name = {"still": "Standing", "back": "Return"}.get(arm, arm.title())
            start = 100 * float(row["bend"] or 0.)
            end = start * trial.RULES.get(arm, 1.)
            path = f"{start:+.0f} to {end:+.0f} cm" if start else "Straight"
            loads = np.flatnonzero(z[f"{source}_belly"])
            info = dict(row, label=name, rules=path, belly_s=loads[0] / 500 if len(loads) else np.inf)
            panels.append((info, z[f"{source}_q"], z[f"{source}_action"], None))
    leg_film.render(model, panels, out / f"exp340-{key}.gif", "340", key, walk, prior=layout == "patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout", choices=(*trial.LAYOUTS, "patch"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.arms)
