"""Exp289 and exp290: distinguish passing over the disc from lying on it, with contact and precision separate."""
import argparse
from pathlib import Path

import numpy as np

from robot import gaze_report, guard_film, guard_report
from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, stop_return

METRICS = ("earlier", "arrived", "left", "timeout", "touch", "near_touch", "blows", "belly", "clean", "pad15",
           "pad3", "push", "energy")
PAIRS = (("face2", ("face10", "free2", "free10")), ("face10", ("free10",)), ("free2", ("free10",)))
LABELS = {"face2": "2 cm + turn", "face10": "10 cm + turn", "free2": "2 cm only", "free10": "10 cm only",
          "deadline": "10 cm at expiry"}


def report(directory, deadline=False):
    rows = guard_report.read(directory / "returns.tsv")
    seeds, rules = stop_return.batch(deadline)
    pairs = (("face2", ("face10", "deadline")), ("face10", ("deadline",))) if deadline else PAIRS
    metrics = (*METRICS, "later") if deadline else METRICS
    n = 2 * len(guard_return.LAYOUTS) * len(stop_return.VIEWS) * len(rules)
    if len(rows) != n * len(seeds):
        raise ValueError("unexpected number of starts")
    summary, contrasts = [], []
    for slip in (0, 1):
        for view in stop_return.VIEWS:
            arms = {}
            for layout in guard_return.LAYOUTS:
                for name in rules:
                    sample = [r for r in rows if (int(r["slip"]), r["view"], r["layout"], r["arm"])
                              == (slip, view, layout, name)]
                    data = gaze_report.group(sample, seeds)
                    arms[layout, name] = data
                    for k in ("post_y", "memory_x", "memory_y"):
                        np.testing.assert_array_equal(data[k], arms[layout, "face2"][k])
                    for k in metrics:
                        if k not in data:
                            data[k] = np.array([int(r[k]) for r in sample])
                    np.testing.assert_array_equal(data["arrived"], data["left"] + data["belly"])
                    row = dict(slip=slip, view=view, layout=layout, arm=name, n=len(sample))
                    for k in metrics:
                        row[k] = data[k].mean() if k in ("push", "energy") else int(data[k].sum())
                    summary.append(row)
            for label, places in (("clear", ("clear",)), ("posts", ("way", "last"))):
                grouped = {a: {k: np.stack([arms[p, a][k] for p in places]) for k in metrics} for a in rules}
                for base, others in pairs:
                    for r in guard_report.paired(grouped, metrics, arms=others, base=base):
                        contrasts.append(dict(slip=slip, view=view, layout=label, base=base, **r))
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, slip, view, seed, rules, deadline=False):
    panels = [(directory / f"{layout}-{slip}-{view}-{name}.npz", LABELS[name]) for name in rules]
    label = f"Seed {seed}    |    {layout}    |    {'Slip' if slip else 'No slip'}    |    {view}"
    number = 290 if deadline else 289
    output = directory / f"exp{number}-{layout}-{slip}-{view}-{seed}.gif"
    guard_film.compare(panels, stop_return.batch(deadline)[0].index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("--view", choices=stop_return.VIEWS, default="forward")
    parser.add_argument("--deadline", action="store_true", help="exp290: relax range only just before expiry")
    parser.add_argument("--rules", choices=LABELS, nargs=3)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        rules = args.rules or ("face2", "face10", "deadline" if args.deadline else "free10")
        if not set(rules).issubset(stop_return.batch(args.deadline)[1]):
            parser.error("rules must belong to the selected experiment")
        for seed in args.seeds:
            film(args.directory, args.layout, int(args.slip), args.view, seed, rules, args.deadline)
    else:
        report(args.directory, args.deadline)
