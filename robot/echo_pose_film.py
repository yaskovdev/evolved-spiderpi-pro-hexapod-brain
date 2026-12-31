"""Exp382. Show the actual choice and subsequent motion, not a counterfactual over an old path."""
import argparse
from pathlib import Path

import numpy as np

from robot import echo_pose, echo_pose_audit, echo_pose_trial as trial, guard_report, leg_film, mirror_trial
from robot import rank_trial, region_report, staged_film


def film(out, seed, mode, panels):
    shape, away, _, _ = rank_trial.design(seed)
    layout = ("away-" if away else "ahead-") + shape
    key = f"view-mid-{mode}", layout, seed
    model = rank_trial.scene(key).physics()
    parts = []
    for panel in panels:
        cell, arm = panel.split(":")
        folder = out / cell
        row, = [r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key and r["arm"] == arm]
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, row, cell.title() + " / ")
        info = part[0]
        info.pop("mark_tick")
        if row["bend"]:
            u, v = echo_pose_audit.offsets(row)
            info.update(goal=row["goal"], rules=f"{row['goal']} : {100 * u:+.0f}/{100 * v:+.0f}")
        parts.append(part)
    target = out / f"exp382-{mode}-{layout}-{seed}.gif"
    leg_film.render(model, parts, target, "382", f"{mode.title()}   |   {layout}", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=rank_trial.omit_trial.MODES)
    parser.add_argument("panels", nargs="+", choices=[f"{c}:{a}" for c in echo_pose.CELLS for a in trial.ROUTES])
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.panels)
