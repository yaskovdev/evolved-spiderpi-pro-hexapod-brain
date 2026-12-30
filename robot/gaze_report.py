"""Exp284 and exp286: paired starts, counting attempts, timeouts, contact and rest separately."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_film, guard_report
from robot.mat_replay import write
from spider import forage2d, gaze_return, guard_return, mat_return

LABELS = {"plain": "No check", "full": "Forward", "dual": "Two cameras", "tilt": "Tilt",
          "blank": "Blank stop", "glance": "Glance", "blank_hold": "Blank + grace", "glance_hold": "Glance + grace"}
PAIRS = (("full", "plain"), ("dual", "full"), ("tilt", "dual"), ("glance", "blank"), ("glance", "full"))
GRACE_PAIRS = (("glance_hold", "glance"), ("glance_hold", "blank_hold"), ("glance_hold", "full"),
               ("blank_hold", "blank"), ("blank_hold", "full"), ("glance", "blank"), ("glance", "full"))


def group(rows, seeds):
    if [int(r["seed"]) for r in rows] != list(seeds):
        raise ValueError("incomplete or unordered batch")
    data = {k: np.array([float(r[k]) for r in rows]) for k in (
        "post_y", "memory_x", "memory_y", "stop", "readings", "touch", "near_touch", "push",
        "blows", "belly", "clean", "pad15", "energy", "blind")}
    data.update(stopped=(data["stop"] >= 0).astype(int), measured=(data["readings"] > 0).astype(int),
                timeout=np.array([int(not r["lay"]) for r in rows]))
    return data


def report(directory, grace=False):
    rows = guard_report.read(directory / "returns.tsv")
    layouts = tuple(guard_return.LAYOUTS)
    modes, seeds = gaze_return.batch(grace)
    if len(rows) != 2 * len(layouts) * len(modes) * len(seeds):
        raise ValueError("unexpected number of starts")
    summary, contrasts = [], []
    draws = np.random.default_rng(286 if grace else 284).integers(len(seeds), size=(10000, len(seeds)))
    for slip in (0, 1):
        arms = {}
        for layout in layouts:
            for mode in modes:
                sample = [r for r in rows if (r["layout"], r["arm"], int(r["slip"])) == (layout, mode, slip)]
                data = group(sample, seeds)
                arms[layout, mode] = data
                for k in ("post_y", "memory_x", "memory_y"):
                    np.testing.assert_array_equal(data[k], arms[layout, modes[0]][k])
                row = dict(slip=slip, layout=layout, arm=mode, n=len(seeds))
                if grace:
                    row["carried"] = sum(int(r["held_steps"]) > 0 for r in sample)
                for k in ("stopped", "measured", "readings", "timeout", "touch", "near_touch", "blows",
                          "belly", "clean", "pad15"):
                    row[k] = int(data[k].sum())
                for k in ("blind", "push", "energy"):
                    row[k] = data[k].mean()
                summary.append(row)
            np.testing.assert_array_equal(arms[layout, "glance"]["stop"], arms[layout, "blank"]["stop"])
            if grace:
                for mode in ("blank", "glance"):
                    for k in ("stop", "readings"):
                        np.testing.assert_array_equal(arms[layout, mode][k], arms[layout, mode + "_hold"][k])
            else:
                np.testing.assert_array_equal(arms[layout, "tilt"]["stop"], arms[layout, "dual"]["stop"])
        for label, places in (("clear", ("clear",)), ("posts", ("way", "last"))):
            for a, b in GRACE_PAIRS if grace else PAIRS:
                for k in ("clean", "belly", "touch", "timeout", "push", "energy"):
                    diff = np.stack([arms[p, a][k] - arms[p, b][k] for p in places])
                    low, high = np.percentile(diff.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5])
                    contrasts.append(dict(slip=slip, layout=label, arm=a, base=b, metric=k, mean=diff.mean(),
                                          lo=low, hi=high, higher=int((diff > 0).sum()), lower=int((diff < 0).sum())))
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, slip, seed, modes, grace=False):
    panels = [(directory / f"{layout}-{slip}-{a}.npz", LABELS[a]) for a in modes]
    label = f"Seed {seed}    |    {layout}    |    {'Slip' if slip else 'No slip'}"
    experiment = 286 if grace else 284
    output = directory / f"exp{experiment}-{layout}-{slip}-{seed}-{modes[-1]}.gif"
    guard_film.compare(panels, gaze_return.batch(grace)[1].index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--slip", action="store_true")
    parser.add_argument("--grace", action="store_true", help="exp286: bridge an empty glance")
    parser.add_argument("--modes", choices=LABELS, nargs=3, default=("full", "blank", "glance"))
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.layout, int(args.slip), seed, args.modes, args.grace)
    else:
        report(args.directory, args.grace)
