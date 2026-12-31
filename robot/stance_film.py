"""Exp387-388. Three scored approaches with the same initial scan and route."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_trial, rank_trial, region_report, staged_film, stance_trial as trial


def film(old, out, seed, mode, layout, gait=None):
    key = "view-mid-" + mode, layout, seed
    model = rank_trial.scene(key, sample=trial.prior.draw).physics()
    reference = gait or "spinhold"
    study = "388" if gait else "387"
    title = mode.title() + " / " + layout.title()
    if gait:
        from robot import stride_model

        title += " / " + stride_model.GAITS[gait]
        arms = [reference, *(f"{gait}-{name}" for name in stride_model.FITS)]
    else:
        arms = [reference, *trial.INSETS]
    parts = []
    for arm in arms:
        folder = old if arm == reference else out
        row, = [r for r in guard_report.read(folder / "returns.tsv") if region_report.key(r) == key and r["arm"] == arm]
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, row)
            info = part[0]
            info.pop("mark_tick")
            if gait:
                info["label"] = "Old" if arm == gait else arm.split("-")[1].title()
            info["sectors"] = {int(d[0]): d[4:11] for d in z[arm + "_decision"]}
            if row["bend"]:
                offset = float(row["bend"]) * 100
                info.update(goal=row["goal"], rules=f"{offset:+.0f}/{offset / 2:+.0f} cm")
            parts.append(part)
    bounds = trial.prior.draw(seed, layout)[1]
    prefix = f"exp388-{gait}" if gait else "exp387"
    leg_film.render(model, parts, out / f"{prefix}-{mode}-{layout}-{seed}.gif", study, title, str(seed), bounds=bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="exp383 for SpinHold or exp387 for In20")
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.prior.MODES)
    parser.add_argument("layout")
    parser.add_argument("--gait", choices=("spinhold", "in20"), help="compare odometers at one stance (exp388)")
    args = parser.parse_args()
    film(args.old, args.out, args.seed, args.mode, args.layout, args.gait)
