"""Exp359. Show the same start and the actual paths taken in the two Pinch rooms."""
import argparse
from pathlib import Path

import numpy as np

from robot import early_routes, early_trial as trial, guard_report, leg_film, mirror_trial, staged_film


def film(out, seed, panels):
    rows = {(r["layout"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if int(r["seed"]) == seed and r["condition"] == trial.CONDITION}
    original = trial.prior.layout(seed, False)
    if not original.endswith("-pinch"):
        raise ValueError("not a Pinch start")
    parts, models = [], {}
    for panel in panels:
        shape, arm = panel.split(":")
        layout = trial.prior.layout(seed, shape == "shift")
        key = trial.CONDITION, layout, seed
        if layout not in models:
            models[layout] = trial.scene(key).physics()
        source = arm
        if arm in early_routes.PATHS and not rows[layout, "spinhold"]["bend"]:
            source = "spinhold"
        with np.load(out / mirror_trial.filename(key)) as z:
            part = staged_film.panel(models[layout], z, rows[layout, source])
        info = part[0]
        info.pop("mark_tick")
        name = info["label"]
        if source != arm:
            name = "No route choice"
        elif arm in early_routes.PATHS and arm != "straight":
            first, second = early_routes.PATHS[arm]
            name = f"{100 * first:+.0f} then {100 * second:+.0f} cm"
        info["label"] = f"{shape.title()} / {name}"
        parts.append(part)
    target = out / f"exp359-{seed}.gif"
    leg_film.render(models[parts[0][0]["layout"]], parts, target, "359", f"Both   |   {original}", str(seed),
                    layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    options = [f"{s}:{a}" for s in ("original", "shift") for a in (*trial.prior.CONTROLS, *early_routes.PATHS)]
    parser.add_argument("panels", nargs="+", choices=options)
    args = parser.parse_args()
    film(args.out, args.seed, args.panels)
