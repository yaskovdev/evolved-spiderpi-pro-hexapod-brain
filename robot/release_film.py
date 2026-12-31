"""Exp378. The interrupted gait, its last two reports and the entire lowering from the scored run."""
import argparse
from pathlib import Path

import numpy as np

from robot import echo_clock, echo_release, leg_film, mirror_trial, rank_trial, speed_loop_report, staged_film
from spider import world2d


def film(out, seed, arms):
    key, = [k for k in rank_trial.keys("train") if k[-1] == seed]
    rows = speed_loop_report.indexed(out / "returns.tsv")
    model = rank_trial.scene(key).physics()
    parts = []
    with np.load(out / mirror_trial.filename(key)) as z:
        for arm in arms:
            r = rows[*key, arm]
            panel = staged_film.panel(model, z, r)
            info = panel[0]
            info.pop("mark_tick")
            if r["due"]:
                tick = int(r["due"])
                i = tick // echo_clock.EVERY
                reports = z[f"{arm}_signal"][i - 1:i + 1, 3]
                ranges = ["-" if x >= world2d.SONAR_MAX else f"{100 * x:.1f}" for x in reports]
                info.update(pause_tick=int(r["cut"]), resume_tick=tick, last_pair=" / ".join(ranges) + " cm")
            parts.append(panel)
    target = out / f"exp378-{seed}.gif"
    leg_film.render(model, parts, target, "378", key[0].split("-")[-1].title(), str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=("spinhold", *echo_release.RULES))
    args = parser.parse_args()
    film(args.out, args.seed, args.arms)
