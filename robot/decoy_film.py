"""Exp374. Show both worlds from scored poses. Blue is only a camera-sector candidate."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from robot import decoy_trial as trial, early_routes, guard_report, leg_film, mirror_trial, staged_film


def display(key):
    _, layout, seed = key
    spec = trial.scene(key).spec()
    start, physical, mask, _ = trial.draw(seed, layout)
    for point, hidden in zip(start["sector_posts"], mask, strict=True):
        if not hidden and point not in physical:
            spec.worldbody.add_geom(name="camera_only", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    pos=[*point, .25], size=[.025, .25, 0.], rgba=[.10, .45, 1., .6],
                                    contype=0, conaffinity=0)
    return spec.compile()


def film(out, seed, mode, panels):
    condition = f"view-mid-{mode}"
    rows = {(r["layout"], r["arm"]): r for r in guard_report.read(out / "returns.tsv")
            if int(r["seed"]) == seed and r["condition"] == condition}
    parts, models = [], {}
    for panel in panels:
        layout, arm = panel.split(":")
        side, stream = layout.split("-")
        key = condition, layout, seed
        if layout not in models:
            models[layout] = display(key)
        row = rows[layout, arm]
        with np.load(out / mirror_trial.filename(key)) as z:
            part = staged_film.panel(models[layout], z, row, prefix=f"{side[0].upper()} {stream.title()} / ")
            info = part[0]
            info.pop("mark_tick")
            info["sectors"] = {int(d[0]): d[4:11] for d in z[f"{arm}_decision"]}
            if row["bend"] and arm in (*early_routes.PATHS, "spinhold"):
                first = float(row["bend"])
                _, second = early_routes.PATHS.get(arm, (first, first / 2))
                info.update(goal=row["goal"], rules=f"{100 * first:+.0f} / {100 * second:+.0f} cm")
            parts.append(part)
    target = out / f"exp374-{mode}-{seed}.gif"
    title = f"{mode.title()}   |   Brown: real   Blue: camera only"
    leg_film.render(models[parts[0][0]["layout"]], parts, target, "374", title, str(seed), layouts=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.MODES)
    parser.add_argument("panels", nargs="+", help="side-stream:arm, e.g. left-twin:spinhold")
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.panels)
