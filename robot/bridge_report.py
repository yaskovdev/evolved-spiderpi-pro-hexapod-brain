"""Exp291: separate a first contact after looking from time still spent against the post."""
import argparse
from pathlib import Path

import numpy as np

from robot import gaze_report, guard_film, guard_report
from robot.mat_replay import write
from spider import bridge_return, forage2d, guard_return, mat_return

TIMES = ("before", "during", "after", "unpaused")
COUNTS = ("no_pause", "prior_hit", "new_hit", "repeat_hit", "unpaused_hit", "pre_checks", "pre_diff",
          "timeout", "touch", "blows", "belly", "clean", "pad15", "pad3")
METRICS = (*COUNTS, *TIMES, "push", "energy")
LABELS = {"forward": "Forward", "glance": "Glance", "bridge": "Bridge", "extended": "11.1 s everywhere"}


def report(directory):
    rows = guard_report.read(directory / "returns.tsv")
    seeds, arms = bridge_return.SEEDS, bridge_return.ARMS
    if len(rows) != 2 * len(guard_return.LAYOUTS) * len(arms) * len(seeds):
        raise ValueError("unexpected number of starts")
    summary, contrasts = [], []
    for slip in (0, 1):
        groups = {}
        for layout in guard_return.LAYOUTS:
            for arm in arms:
                sample = [r for r in rows if (int(r["slip"]), r["layout"], r["arm"]) == (slip, layout, arm)]
                data = gaze_report.group(sample, seeds)
                groups[layout, arm] = data
                for k in METRICS:
                    if k not in data:
                        data[k] = np.array([float(r[k]) for r in sample])
                for k in ("post_y", "memory_x", "memory_y"):
                    np.testing.assert_array_equal(data[k], groups[layout, "forward"][k])
                np.testing.assert_allclose(data["push"], sum(data[k] for k in TIMES))
                np.testing.assert_array_equal(data["touch"], data["new_hit"] + data["prior_hit"] + data["unpaused_hit"])
                np.testing.assert_array_equal(data["clean"], data["belly"] * (1 - data["touch"]))
                row = dict(slip=slip, layout=layout, arm=arm, n=len(sample))
                for k in METRICS:
                    row[k] = int(data[k].sum()) if k in COUNTS else data[k].mean()
                summary.append(row)
        for label, places in (("clear", ("clear",)), ("way", ("way",)), ("last", ("last",)),
                              ("posts", ("way", "last"))):
            paired = {a: {k: np.stack([groups[p, a][k] for p in places]) for k in METRICS} for a in arms}
            for base in ("glance", "extended", "forward"):
                for r in guard_report.paired(paired, METRICS, arms=("bridge",), base=base):
                    contrasts.append(dict(slip=slip, layout=label, base=base, **r))
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, slip, seed, arms):
    panels = [(directory / f"{layout}-{slip}-{a}.npz", LABELS[a]) for a in arms]
    label = f"Seed {seed}    |    {layout}    |    {'Slip' if slip else 'No slip'}"
    output = directory / f"exp291-{layout}-{slip}-{seed}-{arms[0]}.gif"
    guard_film.compare(panels, bridge_return.SEEDS.index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("--arms", choices=LABELS, nargs=3, default=("glance", "bridge", "extended"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.layout, int(args.slip), seed, args.arms)
    else:
        report(args.directory)
