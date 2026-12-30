"""Exp341. Replay actual search, confirmation, gait and lowering on the original clock."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, region_report, staged_trial as trial


def panel(model, z, row, prefix=""):
    arm = row["arm"]
    np.testing.assert_allclose(z[f"{arm}_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
    name = {"still": "Standing", "spinhold": "SpinHold"}.get(arm, arm.title())
    views = {int(t): bool(seen) for t, seen in z[f"{arm}_decision"][:, :2]}
    loads = np.flatnonzero(z[f"{arm}_belly"])
    info = dict(row, label=prefix + name, goal="", search_frames=views, belly_s=loads[0] / 500 if len(loads) else np.inf)
    return info, z[f"{arm}_q"], z[f"{arm}_action"], z[f"{arm}_probe"]


def film(directory, out, condition, layout, seed, arms):
    key = f"{condition}-{layout}-{seed}"
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv")
            if region_report.key(r) == (condition, layout, seed)}
    walk = rows["region"]["walk"]
    if layout == "patch":
        start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
        model = leg_film.scene(directory, start, seed, layout, "ordinary")
    else:
        model = trial.scene(seed, condition, layout).physics()
    with np.load(out / f"{key}.npz") as z:
        panels = [panel(model, z, rows[arm]) for arm in arms]
    leg_film.render(model, panels, out / f"exp341-{key}.gif", "341", key, walk, prior=layout == "patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.arms)
