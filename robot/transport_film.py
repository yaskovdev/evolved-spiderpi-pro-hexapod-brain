"""Exp348. Replay the corrected and uncorrected approaches at the same physical time."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, region_report, staged_film, transport_trial as trial


def film(out, condition, layout, seed, arms):
    key = f"{condition}-{layout}-{seed}"
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv")
            if region_report.key(r) == (condition, layout, seed)}
    model = trial.scene(seed, condition, layout, delays=0).physics()
    with np.load(out / f"{key}.npz") as z:
        panels = [staged_film.panel(model, z, rows[arm]) for arm in arms]
    leg_film.render(model, panels, out / f"exp348-{key}.gif", "348", key, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.out, args.condition, args.layout, args.seed, args.arms)
