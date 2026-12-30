"""Exp332. Show the same scored approach with the second post on either side."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, post_pair_trial as trial


def film(directory, out, condition, layout, seed, arms):
    rows = {(r["layout"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if (r["condition"], int(r["seed"])) == (condition, seed)}
    names = trial.LAYOUTS if layout == "pair" else (layout,)
    walk = rows[names[0], arms[0]]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    models = {k: trial.scene(start, seed, condition, k).physics() for k in names}
    panels = []
    for name in names:
        with np.load(out / f"{condition}-{name}-{seed}.npz") as z:
            for arm in arms:
                row = rows[name, arm]
                np.testing.assert_allclose(z[arm + "_initial"], models[name].body("mat").pos[:2], rtol=0., atol=1e-14)
                label = f"{name.title()} / {arm.title()}" if layout == "pair" else arm.title()
                offset = float(row["bend"] or 0.)
                title = f"{offset * 100:+.0f} cm" if offset else "Straight"
                info = dict(row, label=label, selected="", rules=title)
                panels.append((info, z[f"{arm}_q"], z[f"{arm}_action"], None))
    key = f"{condition}-{layout}-{seed}"
    leg_film.render(models[names[0]], panels, out / f"exp332-{key}.gif", "332", key, walk, layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition", choices=sorted({c for c, *_ in trial.batches()}))
    parser.add_argument("layout", choices=(*trial.LAYOUTS, "pair"))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.arms)
