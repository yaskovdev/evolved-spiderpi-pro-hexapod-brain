"""Exp334. Same motion up to each earlier rest, with four more seconds of physics per panel."""
import argparse
from pathlib import Path

import numpy as np

from robot import early_rest_report, guard_report, leg_film, leg_trial, post_pair_trial, region_report, return_body


def film(directory, out, condition, layout, seed):
    def records(table):
        return [r for r in guard_report.read(out / f"{table}.tsv")
                if region_report.key(r) == (condition, layout, seed)]

    rows = {r["arm"]: r for r in records("branches")}
    estimates = records("estimates")
    names = dict(choice="choice", **early_rest_report.select(estimates, rows))
    if not any(int(rows[k]["clean"]) for k in names.values()):
        clean = [k for k, r in rows.items() if int(r["clean"])]
        if clean:
            names["hindsight"] = min(clean, key=lambda k: int(rows[k]["tick"]))
    chance = {int(r["tick"]): float(r["now"]) for r in estimates}
    walk = rows["choice"]["walk"]
    start = next(r for r in leg_trial.starts(directory) if r["walk"] == walk)
    patch = layout == "patch"
    model = (leg_film.scene(directory, start, seed, layout, condition) if patch else
             post_pair_trial.scene(start, seed, condition, layout).physics())
    key = f"{condition}-{layout}-{seed}"
    panels = []
    with np.load(out / f"{key}.npz") as z:
        for name, arm in names.items():
            r = rows[arm]
            tick = int(r["tick"])
            np.testing.assert_allclose(z[arm + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            label = f"{name.title()}   |   {tick / return_body.HZ:.1f} s"
            if tick in chance and r["stop"] == "rest":
                label += f"   |   P {chance[tick]:.0%}"
            panels.append((dict(r, label=label, rules=""), z[arm + "_q"], z[arm + "_action"], None))
    leg_film.render(model, panels, out / f"exp334-{key}.gif", "334", key, walk, prior=patch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed)
