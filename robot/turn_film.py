"""Exp389. Show the two scored continuations, revealing the votes only at the handoff."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, leg_film, mirror_trial, rank_trial, region_report, staged_film, turn_choice


def film(source, out, seed, mode):
    key, = [k for k in rank_trial.keys("test") if k[2] == seed and k[0] == "view-mid-" + mode]
    choice, = [r for r in guard_report.read(out / "choices.tsv") if region_report.key(r) == key]
    rows = {r["arm"]: r for r in guard_report.read(source / "returns.tsv") if region_report.key(r) == key}
    first, tick = float(choice["first"]), int(choice["turn"])
    model = rank_trial.scene(key).physics()
    parts = []
    with np.load(source / mirror_trial.filename(key)) as z:
        for method, arm in zip(("Taper", "Hold"), turn_choice.PAIRS[first], strict=True):
            part = staged_film.panel(model, z, rows[arm])
            info = part[0]
            info.pop("mark_tick")
            votes = " ".join(m.title() for m in turn_choice.METHODS if choice[m] == arm)
            second = first / 2 if method == "Taper" else first
            info["label"] = f"SpinHold   |   First {100 * first:+.0f} cm"
            info["turn_label"] = tick, f"{method} {100 * second:+.0f} cm   |   {votes or 'None'}"
            info["sectors"] = {int(d[0]): d[4:11] for d in z[arm + "_decision"]}
            parts.append(part)
    title = f"{mode.title()} / {key[1]}"
    leg_film.render(model, parts, out / f"exp389-{mode}-{seed}.gif", "389", title, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="exp360/test or the selected motions")
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=rank_trial.omit_trial.MODES)
    args = parser.parse_args()
    film(args.source, args.out, args.seed, args.mode)
