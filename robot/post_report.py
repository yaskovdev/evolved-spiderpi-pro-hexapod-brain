"""Exp295: compare an exact post after first evidence with exp293's stored approaches."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import guard_film, guard_report, slip_report
from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, post_return, slip_return, step_guard

LABELS = {"ordinary": "Ordinary", "active": "Active", "keep": "Keep", "room": "Room"}
METRICS = ("touch", "blows", "push", "timeout", "belly", "clean", "pad15", "pad3", "energy")


def evidence(path, rows, ordinary):
    """Reconstruct the ordinary check's lifetime from the actual sensor history, without the true post."""
    with np.load(path) as track:
        time, walls, echo = track["time"], track["walls"], track["echo"]
        awake = ~track["asleep"]
        near = walls < 0.9
        points = near & (walls > forage2d.WALL_NEAR + 0.0005)
        narrow = step_guard.narrow_groups(near.reshape(-1, forage2d.WALL_RAYS)).reshape(near.shape)
        short = ((echo > 0.) & (echo < 0.8)) | points.any(axis=2)
        until = np.maximum.reduce((np.where(near.any(axis=2), time, -1.),
                                   np.where(short, time + step_guard.KEEP, -1.),
                                   np.where((points & narrow).any(axis=2), time + step_guard.LONG_KEEP, -1.)))
        active = (np.maximum.accumulate(until, axis=0) >= time) & awake
        hit = post_return.first(track["push"] > 0.)
        np.testing.assert_array_equal(hit, [int(r["first_hit"] or -1) for r in rows])
        at_hit = time == hit
        if not ordinary:
            np.testing.assert_array_equal(active, track["active"])
            np.testing.assert_array_equal((track["supplied"] & at_hit).any(axis=0),
                                          [int(r["supplied_at_hit"]) for r in rows])
        known = np.logical_or.accumulate(active, axis=0)
        return dict(active_at_hit=int((active & at_hit).sum()), expired=int((known & ~active & at_hit).sum()),
                    no_evidence=int((~known & at_hit).sum()))


def report(directory, prior):
    samples = defaultdict(list)
    for r in guard_report.read(prior / "returns.tsv"):
        if r["arm"] in post_return.CONTROLS:
            samples[r["arm"], r["patch"], r["layout"], "ordinary"].append(r)
    for r in guard_report.read(directory / "returns.tsv"):
        samples[r["base"], r["patch"], r["layout"], r["arm"]].append(r)
    summary, contrasts = [], []
    for base in post_return.CONTROLS:
        for patch in slip_return.PATCHES:
            groups = {}
            for layout in guard_return.LAYOUTS:
                for arm in LABELS:
                    rows = samples.pop((base, patch, layout, arm))
                    data, counts, _ = slip_report.describe(rows, patch, layout, arm, post_return.SEEDS)
                    groups[layout, arm] = data
                    for k in ("post_y", "memory_x", "memory_y"):
                        np.testing.assert_array_equal(data[k], groups[layout, "ordinary"][k])
                    np.testing.assert_array_equal(data["clean"], data["belly"] * (1 - data["touch"]))
                    name = f"{layout}-{patch}-{base}"
                    path = prior / f"{name}.npz" if arm == "ordinary" else directory / f"{name}-{arm}.npz"
                    status = evidence(path, rows, arm == "ordinary")
                    if sum(status.values()) != counts["touch"]:
                        raise ValueError("first-hit evidence does not partition touches")
                    counts.update(base=base, before_change=None, supplied_at_hit=None, **status)
                    if arm != "ordinary":
                        for k in ("before_change", "supplied_at_hit"):
                            counts[k] = sum(int(r[k]) for r in rows)
                        if counts["no_evidence"] != sum(int(r["no_evidence"]) for r in rows):
                            raise ValueError("inconsistent first evidence")
                    summary.append(counts)
            for label, layouts in (("posts", ("way", "last")), ("way", ("way",)), ("last", ("last",))):
                block = {a: {k: np.stack([groups[p, a][k] for p in layouts]) for k in METRICS} for a in LABELS}
                for ref, arms in (("ordinary", post_return.ARMS), ("active", ("keep",)), ("keep", ("room",))):
                    for row in guard_report.paired(block, METRICS, arms=arms, base=ref):
                        contrasts.append(dict(layout=label, patch=patch, motion=base, base=ref, **row))
    if samples:
        raise ValueError("unmatched starts")
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


def film(directory, prior, layout, patch, base, seed, arms):
    name = f"{layout}-{patch}-{base}"
    panels = [(prior / f"{name}.npz" if a == "ordinary" else directory / f"{name}-{a}.npz", LABELS[a])
              for a in arms]
    caption = f"Seed {seed}    |    {layout}    |    {patch}    |    {base}"
    path = directory / f"exp295-{name}-{seed}-{arms[0]}.gif"
    guard_film.compare(panels, post_return.SEEDS.index(seed), caption, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--patch", choices=slip_return.PATCHES, default="dry")
    parser.add_argument("--base", choices=post_return.CONTROLS, default="glance")
    parser.add_argument("--arms", choices=LABELS, nargs=3, default=("ordinary", "keep", "room"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        for seed in args.seeds:
            film(args.directory, args.prior, args.layout, args.patch, args.base, seed, args.arms)
    else:
        report(args.directory, args.prior)
