"""Exp335. Show the same bend on both layouts, next to the actual decision."""
import argparse
from pathlib import Path

import numpy as np

from robot import common_route_report as report, guard_report, leg_film, leg_trial, post_pair_trial, region_report


def film(directory, prior, out, condition, seed, arms):
    keys = [(condition, layout, seed) for layout in post_pair_trial.LAYOUTS]
    groups = report.trial.controls(prior)
    extra = guard_report.read(out / "paths.tsv")
    walk = groups[keys[0]]["simple"]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    models, panels = {}, []
    for key in keys:
        _, layout, _ = key
        group = groups[key]
        paths = report.expand(group, [r for r in extra if region_report.key(r) == key])
        model = models[layout] = post_pair_trial.scene(start, seed, condition, layout).physics()
        for arm in arms:
            r = (paths if arm in paths else group)[arm]
            source = r["arm"]
            folder = out if source in report.PATHS else prior
            with np.load(folder / f"{condition}-{layout}-{seed}.npz") as z:
                np.testing.assert_allclose(z[source + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
                label = "Fixed" if arm in paths else arm.title()
                bend = float(r["bend"] or 0.)
                title = f"{bend * 100:+.0f} cm" if bend else "Straight"
                info = dict(r, label=f"{layout.title()} / {label}", selected="", rules=title)
                panels.append((info, z[source + "_q"], z[source + "_action"], None))
    name = f"{condition}-{seed}"
    leg_film.render(models["along"], panels, out / f"exp335-{name}.gif", "335", name, walk, layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=report.ARMS)
    args = parser.parse_args()
    film(args.directory, args.prior, args.out, args.condition, args.seed, args.arms)
