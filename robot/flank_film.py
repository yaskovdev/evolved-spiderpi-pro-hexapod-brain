"""Exp383. Compare the measured paths with all the posts and the seven delivered sectors in view."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import early_routes, flank_trial as trial, guard_report, leg_film, mirror_trial, rank_trial, staged_film


def motion_panel(model, z, row, label):
    part = staged_film.panel(model, z, row)
    info = part[0]
    info.pop("mark_tick")
    info["label"] = label
    info["sectors"] = {int(d[0]): d[4:11] for d in z[row["arm"] + "_decision"]}
    if row["bend"]:
        first = float(row["bend"])
        second = early_routes.PATHS.get(row["arm"], (first, first if row["arm"] == "region" else first / 2))[1]
        info.update(goal=row["goal"], rules=f"{100 * first:+.0f}/{100 * second:+.0f}")
    return part


def film(out, seed, mode, panels, *, study="383", experiment=trial, ledger=None):
    condition = "view-mid-" + mode
    groups = {}
    for r in guard_report.read((ledger or out) / "returns.tsv"):
        if r["condition"] == condition and int(r["seed"]) == seed:
            groups.setdefault(r["layout"], {})[r["arm"]] = r
    parts, layouts, bounds = [], {}, []
    for panel in panels:
        layout, arm = panel.split(":")
        key = condition, layout, seed
        if layout not in layouts:
            layouts[layout] = rank_trial.scene(key, sample=experiment.draw).physics()
            bounds.extend(experiment.draw(seed, layout)[1])
        row = experiment.selected(groups[layout], arm)
        with np.load(out / mirror_trial.filename(key)) as z:
            name = "SpinHold" if arm == "spinhold" else arm.title()
            parts.append(motion_panel(layouts[layout], z, row, f"{layout.title()} / {name}"))
    target = out / f"exp{study}-{mode}-{seed}.gif"
    leg_film.render(next(iter(layouts.values())), parts, target, study, mode.title(), str(seed),
                    layouts=layouts, bounds=bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.MODES)
    parser.add_argument("panels", nargs="+", choices=[f"{s}-{t}:{a}" for s, t, a in
                                                     product(trial.ROOMS, trial.STREAMS, trial.ARMS)])
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.panels)
