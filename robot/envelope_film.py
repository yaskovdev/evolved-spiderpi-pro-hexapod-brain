"""Exp352. Compare signed clearances at departure with the two motions, including their stops."""
import argparse
from pathlib import Path

import numpy as np

from robot import envelope_report, guard_report, leg_film, mirror_report, mirror_trial as trial
from robot import region_report, staged_film


def film(prior, mirror, out, key, controls):
    f = envelope_report.by_start(out / "forecasts.tsv")[key]
    rows = {r["arm"]: r for folder in (prior, mirror) for r in guard_report.read(folder / "returns.tsv")
            if region_report.key(r) == key}
    condition, layout, seed = key
    m = trial.passage.scene(seed, condition, layout).physics()
    name = trial.filename(key)
    with np.load(prior / name) as old, np.load(mirror / name) as other:
        panels = [staged_film.panel(m, old, rows[a]) for a in controls]
        for i, (side, z, arm) in enumerate((("original", old, "spinhold"), ("other", other, "mirror"))):
            panel = staged_film.panel(m, z, rows[arm])
            labels = []
            for k in ("circle", "parts"):
                value = 100 * float(f[f"{side}_{k}"])
                chosen = "*" if int(f[k]) == i else ""
                labels.append(f"{k[0].upper()}{chosen}{value:+.1f}")
            panel[0].update(label=side.title(), goal=rows[arm]["goal"], rules=" ".join(labels) + " cm")
            panels.append(panel)
    leg_film.render(m, panels, out / f"exp352-{Path(name).stem}.gif", "352", f"{condition}-{layout}", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition")
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    parser.add_argument("controls", nargs="*", choices=mirror_report.CONTROLS[:-1])
    args = parser.parse_args()
    film(args.prior, args.mirror, args.out, (args.condition, args.layout, args.seed), args.controls)
