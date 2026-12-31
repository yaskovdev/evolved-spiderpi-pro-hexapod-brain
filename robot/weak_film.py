"""Exp351. Synchronise the same start across sonar models, including the exp348 reference motions."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, staged_film, weak_audit, weak_post, weak_trial as trial


def film(prior, out, layout, seed, panels):
    rows = {(r["condition"], r["arm"]): r for folder in (prior, out)
            for r in guard_report.read(folder / "returns.tsv") if r["layout"] == layout and int(r["seed"]) == seed}
    model = trial.transport.scene(seed, "view-mid-ordinary", layout, delays=0).physics()
    parts = []
    for panel in panels:
        mode, arm = panel.split(":")
        condition = f"view-mid-{mode}"
        folder = prior if mode in weak_audit.REFERENCES else out
        with np.load(folder / f"{condition}-{layout}-{seed}.npz") as z:
            parts.append(staged_film.panel(model, z, rows[condition, arm], mode.title() + " / "))
    leg_film.render(model, parts, out / f"exp351-{layout}-{seed}.gif", "351", layout, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("layout")
    parser.add_argument("seed", type=int)
    modes = (*weak_audit.REFERENCES, *weak_post.MODES)
    parser.add_argument("panels", nargs="+", choices=[f"{m}:{a}" for m in modes for a in trial.staged_trial.ARMS])
    args = parser.parse_args()
    film(args.prior, args.out, args.layout, args.seed, args.panels)
