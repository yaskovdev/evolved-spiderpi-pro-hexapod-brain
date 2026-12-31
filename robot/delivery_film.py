"""Exp364. Compare the clocks from scored six-leg motion, retaining all four seconds of lowering."""
import argparse
from pathlib import Path

import numpy as np

from robot import delivery_trial as trial, guard_report, leg_film, mirror_trial, region_report
from robot import return_body, return_scan, staged_film


def film(out, seed, mode, room, panels):
    layout = trial.old.layout(seed, room + "-echo")
    key = f"view-mid-{mode}", layout, seed
    model = trial.old.scene(key).physics()
    parts = []
    for panel in panels:
        cell, arm = panel.split(":")
        if arm in trial.CONTROLS:
            cell = cell.replace("last", "all")
        folder = trial.folder(out.parent / "exp297", out, cell)
        rows = {r["arm"]: r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key}
        selected = arm
        if arm == "lookplan" and (not rows["spinhold"]["bend"] or float(rows["spinhold"]["bend"])):
            selected = "spinhold"
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, rows[selected])
        info = part[0]
        info.pop("mark_tick")
        if info["interrupt"]:
            tick = int(info["interrupt"])
            info["review"] = tick, tick + len(return_scan.LOOKS) * return_body.HZ
        name = {"spinhold": "SpinHold", "lookplan": "LookPlan"}.get(arm, arm.title())
        channel = "" if arm in trial.CONTROLS else "   |   " + cell.split("-")[1].title()
        info["label"] = f"{name}   |   {trial.CELLS[cell]} s{channel}"
        parts.append(part)
    title = f"{room.title()}   |   {mode.title()}"
    leg_film.render(model, parts, out / f"exp364-{room}-{mode}-{seed}.gif", "364", title, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.old.omit_trial.MODES)
    parser.add_argument("room", choices=("near", "large"))
    options = [f"{cell}:{arm}" for cell in trial.CELLS for arm in trial.ARMS]
    parser.add_argument("panels", nargs="+", choices=options)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.room, args.panels)
