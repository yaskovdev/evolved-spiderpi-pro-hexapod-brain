"""Exp289: distinguish passing over the disc from lying on it, with contact and precision shown separately."""
import argparse
from pathlib import Path

import numpy as np

from robot import gaze_report, guard_film, guard_report
from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, stop_return

METRICS = ("earlier", "arrived", "left", "timeout", "touch", "near_touch", "blows", "belly", "clean", "pad15",
           "pad3", "push", "energy")
PAIRS = (("face2", ("face10", "free2", "free10")), ("face10", ("free10",)), ("free2", ("free10",)))
LABELS = {"face2": "2 cm + turn", "face10": "10 cm + turn", "free2": "2 cm only", "free10": "10 cm only"}


def report(directory):
    rows = guard_report.read(directory / "returns.tsv")
    n = 2 * len(guard_return.LAYOUTS) * len(stop_return.VIEWS) * len(stop_return.RULES)
    if len(rows) != n * len(stop_return.SEEDS):
        raise ValueError("unexpected number of starts")
    summary, contrasts = [], []
    for slip in (0, 1):
        for view in stop_return.VIEWS:
            arms = {}
            for layout in guard_return.LAYOUTS:
                for name in stop_return.RULES:
                    sample = [r for r in rows if (int(r["slip"]), r["view"], r["layout"], r["arm"])
                              == (slip, view, layout, name)]
                    data = gaze_report.group(sample, stop_return.SEEDS)
                    arms[layout, name] = data
                    for k in ("post_y", "memory_x", "memory_y"):
                        np.testing.assert_array_equal(data[k], arms[layout, "face2"][k])
                    for k in ("earlier", "arrived", "left", "pad3"):
                        data[k] = np.array([int(r[k]) for r in sample])
                    np.testing.assert_array_equal(data["arrived"], data["left"] + data["belly"])
                    row = dict(slip=slip, view=view, layout=layout, arm=name, n=len(sample))
                    for k in METRICS:
                        row[k] = data[k].mean() if k in ("push", "energy") else int(data[k].sum())
                    summary.append(row)
            for label, places in (("clear", ("clear",)), ("posts", ("way", "last"))):
                grouped = {a: {k: np.stack([arms[p, a][k] for p in places]) for k in METRICS}
                           for a in stop_return.RULES}
                for base, others in PAIRS:
                    for r in guard_report.paired(grouped, METRICS, arms=others, base=base):
                        contrasts.append(dict(slip=slip, view=view, layout=label, base=base, **r))
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, slip, view, seed, rules):
    panels = [(directory / f"{layout}-{slip}-{view}-{name}.npz", LABELS[name]) for name in rules]
    label = f"Seed {seed}    |    {layout}    |    {'Slip' if slip else 'No slip'}    |    {view}"
    output = directory / f"exp289-{layout}-{slip}-{view}-{seed}.gif"
    guard_film.compare(panels, stop_return.SEEDS.index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("--view", choices=stop_return.VIEWS, default="forward")
    parser.add_argument("--rules", choices=LABELS, nargs=3, default=("face2", "face10", "free10"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.layout, int(args.slip), args.view, seed, args.rules)
    else:
        report(args.directory)
