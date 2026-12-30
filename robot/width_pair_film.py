"""Exp336. Replay the actual selected walks, not a new rollout of the fitted model."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, region_report, width_pair_report as report
from robot import width_pair_trial as trial


def film(directory, out, condition, layout, seed, arms):
    key = condition, layout, seed
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv") if region_report.key(r) == key}
    choice, = [r for r in guard_report.read(out / "choices.tsv") if region_report.key(r) == key]
    walk = rows["region"]["walk"]
    if layout == "patch":
        start = next(r for r in leg_trial.starts(directory) if r["walk"] == walk)
        model = leg_film.scene(directory, start, seed, layout, condition)
    else:
        model = trial.scene(seed, condition, layout).physics()
    name = f"{condition}-{layout}-{seed}"
    panels = []
    with np.load(out / f"{name}.npz") as z:
        for arm in arms:
            source = choice.get(arm, arm)
            row = rows[source]
            np.testing.assert_allclose(z[source + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            bend = float(row["bend"] or 0.)
            title = f"{bend * 100:+.0f} cm" if bend else "Straight"
            info = dict(row, label=arm.title(), rules=title)
            panels.append((info, z[f"{source}_q"], z[f"{source}_action"], None))
    leg_film.render(model, panels, out / f"exp336-{name}.gif", "336", name, walk, prior=layout == "patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout", choices=(*trial.LAYOUTS, "patch"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=report.ARMS)
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.arms)
