"""Exp293: what is left of the missed landing after measuring translation?"""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_film, guard_report, slip_report
from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, slip_return, stride_return

LABELS = {"walk": "Walk", "walk_meter": "Walk + meter", "glance": "Glance", "meter": "Glance + meter",
          "half": "Half correction", "through": "Through pause", "restart": "From restart"}
METRICS = (*slip_report.METRICS, "touched_belly", "missed", "hit_by_change", "correction")


def audit(directory, patch, layout, arm, rows):
    base = "walk" if arm == "walk_meter" else "glance"
    paths = [directory / f"{layout}-{patch}-{key}.npz" for key in (base, arm)]
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        change = b["correction"]
        first = np.array([int(r["corrected"]) for r in rows])
        np.testing.assert_array_equal(first, np.where(change.any(axis=0), (change > 0).argmax(axis=0), -1))
        np.testing.assert_allclose(change.sum(axis=0), [float(r["correction"]) for r in rows])
        end = np.where(first >= 0, first, mat_return.LIMIT)
        if not slip_report.matching_prefix(a, b, end).all():
            raise ValueError(f"earlier change in {layout} {patch} {arm}")
        # The measured translation can change only the following command.
        through = a["time"] <= end
        for k in ("push", "blows", "loss"):
            np.testing.assert_array_equal(a[k][through], b[k][through], err_msg=k)


def report(directory):
    rows = guard_report.read(directory / "returns.tsv")
    arms, seeds = stride_return.ARMS, stride_return.SEEDS
    if len(rows) != len(slip_return.PATCHES) * len(guard_return.LAYOUTS) * len(arms) * len(seeds):
        raise ValueError("unexpected number of starts")
    summary, contrasts, groups = [], [], {}
    for patch in slip_return.PATCHES:
        for layout in guard_return.LAYOUTS:
            for arm, meter in arms.items():
                sample = [r for r in rows if (r["patch"], r["layout"], r["arm"]) == (patch, layout, arm)]
                data, counts, _ = slip_report.describe(sample, patch, layout, arm, seeds)
                if meter:
                    audit(directory, patch, layout, arm, sample)
                groups[patch, layout, arm] = data
                for k in ("post_y", "memory_x", "memory_y"):
                    np.testing.assert_array_equal(data[k], groups["dry", layout, "walk"][k])
                first = np.array([int(r["corrected"]) for r in sample])
                hit = np.array([int(r["first_hit"] or -1) for r in sample])
                data.update(touched_belly=data["belly"] - data["clean"], missed=1 - data["belly"],
                            hit_by_change=((hit >= 0) & ((first < 0) | (hit <= first))).astype(int),
                            correction=np.array([float(r["correction"]) for r in sample]))
                np.testing.assert_array_equal(hit >= 0, data["touch"])
                np.testing.assert_array_equal(data["clean"], data["belly"] * (1 - data["touch"]))
                for k in ("touched_belly", "missed", "hit_by_change"):
                    counts[k] = int(data[k].sum())
                counts.update(corrected=int((first >= 0).sum()), correction=data["correction"].mean())
                summary.append(counts)
        for label, places in (("clear", ("clear",)), ("posts", ("way", "last")), ("last", ("last",))):
            block = {a: {k: np.stack([groups[patch, p, a][k] for p in places]) for k in METRICS} for a in arms}
            for base, variants in (("walk", ("walk_meter", "glance")), ("walk_meter", ("meter",)),
                                   ("glance", ("meter", "half", "through", "restart")), ("restart", ("through",))):
                for r in guard_report.paired(block, METRICS, arms=variants, base=base):
                    contrasts.append(dict(layout=label, patch=patch, base=base, **r))
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, patch, seed, arms):
    panels = [(directory / f"{layout}-{patch}-{arm}.npz", LABELS[arm]) for arm in arms]
    label = f"Seed {seed}    |    {layout}    |    {patch}"
    output = directory / f"exp293-{layout}-{patch}-{seed}-{arms[0]}.gif"
    guard_film.compare(panels, stride_return.SEEDS.index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--patch", choices=slip_return.PATCHES, default="original")
    parser.add_argument("--arms", choices=LABELS, nargs=3, default=("glance", "half", "meter"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.layout, args.patch, seed, args.arms)
    else:
        report(args.directory)
