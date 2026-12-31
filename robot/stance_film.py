"""Exp387. Three scored approaches with the same initial scan and route."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_trial, rank_trial, region_report, staged_film, stance_trial as trial


def film(old, out, seed, mode, layout):
    key = "view-mid-" + mode, layout, seed
    model = rank_trial.scene(key, sample=trial.prior.draw).physics()
    parts = []
    for arm in ("spinhold", *trial.INSETS):
        folder = old if arm == "spinhold" else out
        row, = [r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key and r["arm"] == arm]
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, row)
            info = part[0]
            info.pop("mark_tick")
            info["sectors"] = {int(d[0]): d[4:11] for d in z[arm + "_decision"]}
            if row["bend"]:
                offset = float(row["bend"]) * 100
                info.update(goal=row["goal"], rules=f"{offset:+.0f}/{offset / 2:+.0f} cm")
            parts.append(part)
    bounds = trial.prior.draw(seed, layout)[1]
    leg_film.render(model, parts, out / f"exp387-{mode}-{layout}-{seed}.gif", "387",
                    mode.title() + " / " + layout.title(), str(seed), bounds=bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="exp383")
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.prior.MODES)
    parser.add_argument("layout")
    args = parser.parse_args()
    film(args.old, args.out, args.seed, args.mode, args.layout)
