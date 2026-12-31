"""Exp381. Show the original forced descent alongside the continuation on its real clock."""
import argparse
from pathlib import Path

import numpy as np

from robot import deadline_trial as trial, decoy_film, guard_report, leg_film, mirror_trial, staged_film


def film(out, seed, mode, layout, arm):
    key = f"view-mid-{mode}", layout, seed
    if key not in set(trial.keys()):
        raise ValueError("not a scheduled start")
    model = decoy_film.display(key) if layout.endswith("-twin") else trial.scene(key).physics()
    name = mirror_trial.filename(key)
    parts = []
    for clock, path in ((trial.early_trial.SECONDS, out.parent / trial.source(layout)), (trial.SECONDS, out)):
        rows = {r["arm"]: r for r in guard_report.read(path / "returns.tsv")
                if (r["condition"], r["layout"], int(r["seed"])) == key}
        ref = out / "reference" / name
        with np.load(ref if path != out and ref.exists() else path / name) as z:
            for a in ("spinhold", arm):
                source = a if rows["spinhold"]["bend"] else "spinhold"
                part = staged_film.panel(model, z, rows[source])
                info = part[0]
                info.pop("mark_tick")
                title = "No departure" if source != a else info["label"]
                info.update(label=f"{clock} s / {title}")
                parts.append(part)
    target = out / f"exp381-{mode}-{layout}-{seed}-{arm}.gif"
    title = f"{mode.title()}   |   {layout}"
    leg_film.render(model, parts, target, "381", title, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=("ordinary", "silent", "both"))
    parser.add_argument("layout")
    parser.add_argument("arm", choices=trial.PATHS)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.layout, args.arm)
