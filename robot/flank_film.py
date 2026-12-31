"""Exp383. Compare the measured paths with all the posts and the seven delivered sectors in view."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import early_routes, flank_trial as trial, guard_report, leg_film, mirror_trial, rank_trial, staged_film


def comparison(out, seed, mode, panels):
    condition = "view-mid-" + mode
    groups = {}
    for r in guard_report.read(out / "returns.tsv"):
        if r["condition"] == condition and int(r["seed"]) == seed:
            groups.setdefault(r["layout"], {})[r["arm"]] = r
    parts, layouts, bounds = [], {}, []
    for panel in panels:
        layout, arm = panel.split(":")
        key = condition, layout, seed
        if layout not in layouts:
            layouts[layout] = rank_trial.scene(key, sample=trial.draw).physics()
            bounds.extend(trial.draw(seed, layout)[1])
        row = trial.selected(groups[layout], arm)
        with np.load(out / mirror_trial.filename(key)) as z:
            part = staged_film.panel(layouts[layout], z, row)
            info = part[0]
            info.pop("mark_tick")
            name = "SpinHold" if arm == "spinhold" else arm.title()
            info["label"] = f"{layout.title()} / {name}"
            info["sectors"] = {int(d[0]): d[4:11] for d in z[row["arm"] + "_decision"]}
            if row["bend"]:
                first = float(row["bend"])
                second = early_routes.PATHS.get(row["arm"], (first, first if arm == "region" else first / 2))[1]
                info.update(goal=row["goal"], rules=f"{100 * first:+.0f}/{100 * second:+.0f}")
            parts.append(part)
    return parts, layouts, bounds


def film(out, seed, mode, panels):
    parts, layouts, bounds = comparison(out, seed, mode, panels)
    target = out / f"exp383-{mode}-{seed}.gif"
    leg_film.render(next(iter(layouts.values())), parts, target, "383", mode.title(), str(seed),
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
