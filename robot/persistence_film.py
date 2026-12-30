"""Exp328. Replay the same start across camera models or search actions."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, persistence_trial, view_persistence


def film(directory, out, facing, layout, seed, panels):
    rows = {(r["condition"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if (r["layout"], int(r["seed"])) == (layout, seed)}
    walk = rows["independent-" + facing, "simple"]["walk"]
    start = next(r for r in leg_trial.starts(directory) if r["walk"] == walk)
    model = leg_film.scene(directory, start, seed, layout, facing)
    parts = []
    for panel in panels:
        camera, arm = panel.split(":")
        condition = f"{camera}-{facing}"
        row = rows[condition, arm]
        name = {"spinhold": "SpinHold", "searchhold": "SearchHold"}.get(arm, arm.title())
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            np.testing.assert_allclose(z[arm + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            views = {int(t): bool(seen) for t, seen in z[arm + "_decision"][:, :2]}
            info = dict(row, label=f"{camera.title()} / {name}", search_frames=views, goal="")
            parts.append((info, z[arm + "_q"], z[arm + "_action"], z[arm + "_probe"]))
    key = f"{facing}-{layout}-{seed}"
    leg_film.render(model, parts, out / f"exp328-{key}.gif", "328", key, walk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("facing", choices=("ordinary", "rotated"))
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", choices=[f"{camera}:{arm}" for camera in view_persistence.MODELS
                                                    for arm in persistence_trial.ARMS])
    args = parser.parse_args()
    film(args.directory, args.out, args.facing, args.layout, args.seed, args.panels)
