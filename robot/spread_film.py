"""Exp375 and 377. Replay the proposed and retained paths on the scored physical trajectories."""
import argparse
from pathlib import Path

import numpy as np

from robot import decoy_film, decoy_trial, guard_report, leg_film, mirror_trial, rank_film, rank_trial
from robot import scenario_choices, spread_choices, spread_report


def film(out, seed, mode, panels, study=375):
    methods = spread_report.METHODS if study == 375 else (*rank_film.METHODS, *scenario_choices.METHODS)
    twin = seed >= decoy_trial.FIRST
    pilot = seed in decoy_trial.PILOT or seed in rank_trial.SPLITS["pilot"]
    test, rooms = spread_choices.sources(out.parent, pilot)
    source = rooms if twin else test
    condition = "view-mid-" + mode

    def records(path):
        return [r for r in guard_report.read(path) if int(r["seed"]) == seed and r["condition"] == condition]

    choices = {r["layout"]: r for r in records(out / "choices.tsv")}
    rows = {}
    for r in records(source / "returns.tsv"):
        rows.setdefault(r["layout"], {})[r["arm"]] = r
    parts, models = [], {}
    for panel in panels:
        if twin:
            side, name = panel.split(":")
            layout = f"{side}-twin"
        else:
            name = panel
            layout, = rows
        key = condition, layout, seed
        if layout not in models:
            models[layout] = decoy_film.display(key) if twin else rank_trial.scene(key).physics()
        arm = name
        if name in methods:
            arm = choices[layout][name] if rows[layout]["spinhold"]["bend"] else "spinhold"
        with np.load(source / mirror_trial.filename(key)) as z:
            part = rank_film.panel(models[layout], z, rows[layout], None, arm)
            info = part[0]
            info["sectors"] = {int(d[0]): d[4:11] for d in z[f"{arm}_decision"]}
            if name in methods:
                info["label"] = name.title()
            if twin:
                info["label"] = f"{side.title()} / " + info["label"]
            parts.append(part)
    title = "Brown: real   Blue: camera only" if twin else layout
    target = out / f"exp{study}-{mode}-{seed}.gif"
    leg_film.render(models[layout], parts, target, str(study), f"{mode.title()}   |   {title}", str(seed),
                    layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=rank_trial.omit_trial.MODES)
    parser.add_argument("panels", nargs="+", help="policy, prefixed with left: or right: for Twin")
    parser.add_argument("--study", type=int, choices=(375, 377), default=375)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.panels, args.study)
