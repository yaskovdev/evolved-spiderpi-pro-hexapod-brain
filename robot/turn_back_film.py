"""Exp337. Compare the original route with a continuation in the same or reflected room."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, post_pair_trial, region_report
from robot import turn_back_report as report, turn_back_trial as trial


def film(directory, prior, fixed, out, floor, layout, seed, arms):
    condition = f"{floor}-silent-first-ghost"
    layouts = post_pair_trial.LAYOUTS if layout == "pair" else (layout,)
    keys = [(condition, name, seed) for name in layouts]
    extra = guard_report.read(out / "paths.tsv")
    groups = {}
    for key, g, paths in trial.menus(prior, fixed):
        if key in keys:
            report.extend(g, paths, [r for r in extra if region_report.key(r) == key])
            groups[key] = g
    walk = groups[keys[0]]["residual"]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    models, panels = {}, []
    for key in keys:
        name = key[1]
        model = models[name] = post_pair_trial.scene(start, seed, condition, name).physics()
        for arm in arms:
            r = groups[key][arm]
            source = r["arm"]
            folder = out if source in report.NEW else fixed if source in report.old.PATHS else prior
            with np.load(folder / f"{condition}-{name}-{seed}.npz") as z:
                np.testing.assert_allclose(z[source + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
                label = "Fixed" if arm in report.OPTIONS else "Return" if arm == "back" else arm.title()
                first = 100 * float(r["bend"] or 0.)
                second = float(r.get("exit_cm", first))
                title = f"{first:+.0f} to {second:+.0f} cm" if first else "Straight"
                info = dict(r, label=f"{name.title()} / {label}", rules=title, selected="")
                panels.append((info, z[source + "_q"], z[source + "_action"], None))
    name = f"{floor}-{layout}-{seed}"
    leg_film.render(models[layouts[0]], panels, out / f"exp337-{name}.gif", "337", name, walk, layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("floor", choices=post_pair_trial.FACTORS[0])
    parser.add_argument("layout", choices=(*post_pair_trial.LAYOUTS, "pair"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=(*report.ARMS, *report.OPTIONS))
    args = parser.parse_args()
    film(args.directory, args.prior, args.fixed, args.out, args.floor, args.layout, args.seed, args.arms)
