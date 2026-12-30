"""Exp292: what was lost before and after seeing the disc, and which stops still work?"""
import argparse
from pathlib import Path

import numpy as np

from robot import gaze_report, guard_film, guard_report
from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, slip_return

METRICS = ("measured", "timeout", "touch", "blows", "arrived", "belly", "clean", "pad15", "pad3", "push",
           "energy", "lost")
LABELS = {"forward": "Walk", "blank": "Blank", "glance": "Glance", "precise": "Glance 2 cm"}


def describe(rows, patch, layout, arm):
    data = gaze_report.group(rows, slip_return.SEEDS)
    for k in ("arrived", "pad3", "lost"):
        data[k] = np.array([float(r[k]) for r in rows])
    counts = dict(patch=patch, layout=layout, arm=arm, n=len(rows))
    for k in METRICS:
        counts[k] = data[k].mean() if k in ("push", "energy", "lost") else int(data[k].sum())
    timing = []
    for measured in (False, True):
        part = [r for r in rows if bool(int(r["readings"])) == measured]
        if not part:
            continue
        stats = dict(patch=patch, layout=layout, arm=arm, measured=int(measured), n=len(part),
                     clean=sum(int(r["clean"]) for r in part), lost=np.mean([float(r["lost"]) for r in part]))
        for k in ("before_reading", "after_reading"):
            stats[k] = np.mean([float(r[k]) for r in part]) if measured else None
        if measured:
            np.testing.assert_allclose(stats["before_reading"] + stats["after_reading"], stats["lost"], atol=1e-12)
        timing.append(stats)
    return data, counts, timing


def report(directory):
    rows = guard_report.read(directory / "returns.tsv")
    patches, arms = slip_return.PATCHES, slip_return.ARMS
    if len(rows) != len(patches) * len(arms) * len(guard_return.LAYOUTS) * len(slip_return.SEEDS):
        raise ValueError("unexpected number of starts")
    summary, timing, contrasts = [], [], []
    groups = {}
    for patch in patches:
        for layout in guard_return.LAYOUTS:
            for arm in arms:
                sample = [r for r in rows if (r["patch"], r["layout"], r["arm"]) == (patch, layout, arm)]
                data, counts, split = describe(sample, patch, layout, arm)
                groups[patch, layout, arm] = data
                for k in ("post_y", "memory_x", "memory_y"):
                    np.testing.assert_array_equal(data[k], groups["dry", layout, "forward"][k])
                summary.append(counts)
                timing.extend(split)
    for label, places in (("clear", ("clear",)), ("posts", ("way", "last"))):
        for patch in patches:
            block = {a: {k: np.stack([groups[patch, p, a][k] for p in places]) for k in METRICS} for a in arms}
            for base in ("forward", "blank", "precise"):
                for r in guard_report.paired(block, METRICS, arms=("glance",), base=base):
                    contrasts.append(dict(layout=label, patch=patch, base_patch=patch, base=base, **r))
        by_patch = {a: {k: np.stack([groups[a, p, "glance"][k] for p in places]) for k in METRICS} for a in patches}
        for r in guard_report.paired(by_patch, METRICS, arms=("dry", "late", "long"), base="original"):
            contrasts.append(dict(layout=label, patch=r.pop("arm"), base_patch="original", base="glance",
                                  arm="glance", **r))
    write(directory / "layouts.tsv", summary)
    write(directory / "timing.tsv", timing)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, layout, seed, patch):
    if patch:
        panels = [(directory / f"{layout}-{patch}-{a}.npz", LABELS[a]) for a in ("forward", "blank", "glance")]
    else:
        panels = [(directory / f"{layout}-{p}-glance.npz", p.title()) for p in ("original", "late", "long")]
    label = f"Seed {seed}    |    {layout}    |    {patch or 'glance'}"
    output = directory / f"exp292-{layout}-{patch or 'glance'}-{seed}.gif"
    guard_film.compare(panels, slip_return.SEEDS.index(seed), label, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--patch", choices=slip_return.PATCHES, help="compare views on this patch instead of patches")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.layout, seed, args.patch)
    else:
        report(args.directory)
