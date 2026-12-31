"""Exp380. Use the scored traces and mark the rotate-first seconds identified in the audit."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_film, mirror_trial, rank_trial, speed_loop_report, staged_film, waypoint_heading


def film(out, seed, arms):
    key, = [k for k in rank_trial.keys("train") if k[-1] == seed]
    model = rank_trial.scene(key).physics()
    train = out.parent / "exp360/train"
    name = mirror_trial.filename(key)
    reference = out / "reference" / name
    audit = speed_loop_report.indexed(out / "audit.tsv")
    parts = []
    for a in arms:
        source = train if a == "spinhold" else out
        row = speed_loop_report.indexed(source / "returns.tsv")[*key, a]
        with np.load(reference if a == "spinhold" and reference.exists() else source / name) as z:
            panel = staged_film.panel(model, z, row)
        info = panel[0]
        info.pop("mark_tick")
        turns = audit[*key, a]["turns"]
        info.update(aligning=set(map(int, turns.split(","))) if turns else set(),
                    goal=row["goal"], rules=f"Bend {100 * float(row['bend']):+.0f} cm")
        parts.append(panel)
    leg_film.render(model, parts, out / f"exp380-{seed}.gif", "380", key[0].split("-")[-1].title(), str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=("spinhold", *waypoint_heading.ARMS))
    args = parser.parse_args()
    film(args.out, args.seed, args.arms)
