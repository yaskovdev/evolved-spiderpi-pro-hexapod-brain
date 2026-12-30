"""Exp329. Replay chosen detours and, separately labelled, alternatives known only in hindsight."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, leg_trial, menu_report, route_menu, wall_trial


def film(directory, prior, out, condition, layout, seed, arms, support=None):
    key = f"{condition}-{layout}-{seed}"
    rows = {}
    for table in ("returns", "paths"):
        for r in guard_report.read(out / f"{table}.tsv"):
            if (r["condition"], r["layout"], int(r["seed"])) == (condition, layout, seed):
                rows[r["arm"]] = r
    if support:
        choice, = [r for r in guard_report.read(support / "choices.tsv")
                   if (r["condition"], r["layout"], int(r["seed"])) == (condition, layout, seed)]
        for arm in route_menu.CHECKS:
            rows[arm] = rows[choice[arm]]
    walk = rows["simple"]["walk"]
    start = next(s for s in leg_trial.starts(directory) if s["walk"] == walk)
    model = wall_trial.scene(start, seed, condition, layout).physics()
    parts = []
    for arm in arms:
        if arm.startswith("path"):
            bend = menu_report.OFFSETS[int(arm[4:])]
            row = next(r for k, r in rows.items() if (k in ("simple", "memory") or k.startswith("path"))
                       and r["bend"] and float(r["bend"]) == bend)
            label = "Hindsight"
        else:
            row = rows[arm]
            label = arm.title()
        source = row["selected"] if row["arm"] in route_menu.ARMS else row["arm"]
        folder = out if source.startswith("path") else prior
        offset = float(row["bend"] or 0.)
        title = f"{offset * 100:+.0f} cm" if offset else "Straight"
        with np.load(folder / f"{key}.npz") as z:
            np.testing.assert_allclose(z[source + "_initial"], model.body("mat").pos[:2], rtol=0., atol=1e-14)
            info = dict(row, label=label, selected="", rules=title)
            parts.append((info, z[source + "_q"], z[source + "_action"], None))
    number = "331" if support else "329"
    leg_film.render(model, parts, (support or out) / f"exp{number}-{key}.gif", number, key, walk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp326")
    parser.add_argument("out", type=Path)
    parser.add_argument("condition", choices=sorted({c for c, *_ in wall_trial.batches()}))
    parser.add_argument("layout", choices=wall_trial.LAYOUTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="+", choices=[*menu_report.ARMS, *route_menu.CHECKS,
                                                  *(f"path{i}" for i in range(9))])
    parser.add_argument("--support", type=Path, help="exp331 results")
    args = parser.parse_args()
    if not args.support and set(args.arms).intersection(route_menu.CHECKS):
        parser.error("specify --support for the additional rules")
    film(args.directory, args.prior, args.out, args.condition, args.layout, args.seed, args.arms, args.support)
