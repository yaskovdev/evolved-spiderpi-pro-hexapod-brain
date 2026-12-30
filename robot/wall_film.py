"""Exp326. Compare the same stored poses across policies or across one sensor switch."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, wall_trial


def film(directory, out, condition, layout, seed, switch):
    rows = {(r["condition"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if (r["layout"], int(r["seed"])) == (layout, seed)}
    row = rows[condition, "simple"]
    start = next(r for r in leg_trial.starts(directory) if r["walk"] == row["walk"])
    model = wall_trial.scene(start, seed, condition, layout).physics()
    arms = ("simple", "memory", "centre", "spread")
    comparisons = [(condition, arm, arm.title()) for arm in arms]
    key = f"{condition}-{layout}-{seed}"
    if switch:
        i = ("echo", "camera", "disc").index(switch) + 1
        parts = condition.split("-")
        comparisons = [("-".join((*parts[:i], value, *parts[i + 1:])), arm, f"{arm.title()} {value}")
                       for arm in ("memory", "spread") for value in wall_trial.FACTORS[i]]
        parts[i] = switch
        key = f"{'-'.join(parts)}-{layout}-{seed}"
    panels = []
    for setting, arm, name in comparisons:
        with np.load(out / f"{setting}-{layout}-{seed}.npz") as z:
            q = z[f"{arm}_q"]
            np.testing.assert_allclose(z[f"{arm}_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            source = rows[setting, arm]
            r = dict(source, label=name, rules="visual" if source["selected"] == "memory" else "")
            panels.append((r, q, z[f"{arm}_action"], None))
    leg_film.render(model, panels, out / f"exp326-{key}.gif", "326", key, start["walk"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition", choices=sorted({c for c, *_ in wall_trial.batches()}))
    parser.add_argument("layout", choices=wall_trial.LAYOUTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--switch", choices=("echo", "camera", "disc"))
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.switch)
