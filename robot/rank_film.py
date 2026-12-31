"""Exp360. Show the scored six-leg walks, revealing each pair of offsets only at the choice."""
import argparse
from pathlib import Path

import numpy as np

from robot import early_routes, early_trial, guard_report, leg_film, mirror_trial, rank_trial, region_report
from robot import staged_film
from robot.rank_fit import METHODS


def panel(model, z, rows, choice, name):
    arm = choice[name] if name in METHODS and choice else name
    if not rows["spinhold"]["bend"] and (name in METHODS or name in early_routes.PATHS):
        arm = "spinhold"
    row = rows[arm]
    part = staged_film.panel(model, z, row)
    info = part[0]
    info.pop("mark_tick")
    if name in METHODS:
        info["label"] = name.title()
    if row["bend"] and (arm in early_routes.PATHS or arm == "spinhold"):
        first = float(row["bend"])
        _, second = early_routes.PATHS.get(arm, (first, first / 2))
        info.update(goal=row["goal"], rules=f"{100 * first:+.0f} / {100 * second:+.0f} cm")
    return part


def film(out, seed, mode, arms, pinch):
    if pinch:
        source = out.parent / "exp359"
        layout = early_trial.prior.layout(seed, pinch == "shift")
        make_scene, study = early_trial.scene, "challenge"
    else:
        source = out / "test"
        shape, away, _, _ = rank_trial.design(seed)
        layout = ("away-" if away else "ahead-") + shape
        make_scene, study = rank_trial.scene, "test"
    key = f"view-mid-{mode}", layout, seed
    rows = {r["arm"]: r for r in guard_report.read(source / "returns.tsv") if region_report.key(r) == key}
    choice = None
    if rows["spinhold"]["bend"] and any(a in METHODS for a in arms):
        choice, = [r for r in guard_report.read(out / f"{study}-choices.tsv") if region_report.key(r) == key]
    model = make_scene(key).physics()
    with np.load(source / mirror_trial.filename(key)) as z:
        parts = [panel(model, z, rows, choice, a) for a in arms]
    target = out / f"exp360-{mode}-{layout}-{seed}.gif"
    leg_film.render(model, parts, target, "360", f"{mode.title()}   |   {layout}", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=rank_trial.omit_trial.MODES)
    parser.add_argument("arms", nargs="+", choices=(*early_trial.prior.CONTROLS, *early_routes.PATHS, *METHODS))
    parser.add_argument("--pinch", choices=("original", "shift"))
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.arms, args.pinch)
