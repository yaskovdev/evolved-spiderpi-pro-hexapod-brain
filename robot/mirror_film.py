"""Exp349. Show both scored walks, with the lateral offsets actually sent to pursuit."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_report, mirror_trial as trial, region_report, staged_film


def film(prior, out, key, controls):
    rows = {r["arm"]: r for folder in (prior, out) for r in guard_report.read(folder / "returns.tsv")
            if region_report.key(r) == key}
    condition, layout, seed = key
    model = trial.passage.scene(seed, condition, layout).physics()
    name = trial.filename(key)
    with np.load(prior / name) as old, np.load(out / name) as alt:
        parts = [staged_film.panel(model, old, rows[arm]) for arm in controls]
        for source, arm in ((old, "spinhold"), (alt, "mirror")):
            panel = staged_film.panel(model, source, rows[arm])
            info = panel[0]
            bend = float(info["bend"])
            info["label"] += f" {100 * bend:+.0f}/{50 * bend:+.0f} cm"
            parts.append(panel)
    leg_film.render(model, parts, out / f"exp349-{Path(name).stem}.gif", "349", f"{condition}-{layout}", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("controls", nargs="*", choices=mirror_report.CONTROLS[:-1])
    args = parser.parse_args()
    film(args.prior, args.out, (args.condition, args.layout, args.seed), args.controls)
