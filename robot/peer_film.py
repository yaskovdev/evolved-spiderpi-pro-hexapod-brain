"""Exp384. Same proposal, different exploratory motions and different use of the reports."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_trial, peer_trial as trial, rank_trial, region_report
from robot import return_body, return_scan, staged_film


def film(out, seed, mode, layout, arms):
    key = f"view-mid-{mode}", layout, seed
    model = rank_trial.scene(key, sample=trial.prior.draw).physics()
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv") if region_report.key(r) == key}
    panels = []
    with np.load(out / mirror_trial.filename(key)) as z:
        for arm in arms:
            row = rows[arm]
            panel = staged_film.panel(model, z, row)
            info = panel[0]
            info.pop("mark_tick")
            begin = int(row["interrupt"])
            status = ("Step" if arm.startswith("peer") else "Turn") + "   |   " + row["proposal"]
            info.update(label=arm.replace("-", " ").title(),
                        delay=(begin, begin + len(return_scan.LOOKS) * return_body.HZ, status),
                        sectors={int(d[0]): d[4:11] for d in z[arm + "_decision"]})
            if row["bend"]:
                offsets = (100 * float(row[k]) for k in ("bend", "second"))
                info.update(goal=row["goal"], rules="/".join(f"{x:+.0f}" for x in offsets))
            panels.append(panel)
    target = out / f"exp384-{mode}-{layout}-{seed}.gif"
    leg_film.render(model, panels, target, "384", f"{mode.title()}   |   {layout}", str(seed),
                    bounds=trial.prior.draw(seed, layout)[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.prior.MODES)
    parser.add_argument("layout")
    parser.add_argument("arms", nargs="+", choices=trial.ARMS)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.layout, args.arms)
