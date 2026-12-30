"""Exp296: score the second look against a matched pause and a longer local estimate."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import guard_film, guard_report, slip_report
from robot.mat_replay import write
from spider import forage2d, gaze_return, guard_return, local_mat, mat_return, post_return, recheck_return, slip_return

METRICS = ("touch", "from_trigger", "during", "push", "blows", "timeout", "arrived", "left", "belly",
           "clean", "pad15", "pad3", "energy")


def audit(prefix, trigger, fresh):
    """Reconstruct the first eligible decision from the unmodified walk, including the frame of lying down."""
    pause = gaze_return.PAUSE
    with np.load(f"{prefix}-once.npz") as once:
        t, start = once["time"], once["start"]
        last = np.maximum.accumulate(np.where(once["seen"], t, -1), axis=0)
        expiry = last + local_mat.WINDOW + pause * (last <= start)
        distance = np.linalg.norm(once["target"] - once["pos"], axis=-1)
        eligible = (start >= 0) & (t > start + pause) & (t + pause < mat_return.LIMIT) & once["use"]
        eligible[1:] &= ~once["asleep"][:-1]
        np.testing.assert_array_equal(post_return.first(eligible & ((distance <= 0.20) | (t == expiry))), trigger)
    stopped = (trigger >= 0) & (t >= trigger) & (t < trigger + pause)
    down = stopped & ((t == trigger + 2) | (t == trigger + 3))
    with np.load(f"{prefix}-blank.npz") as blank, np.load(f"{prefix}-again.npz") as again:
        for run in (blank, again):
            np.testing.assert_array_equal(run["second"], stopped)
            np.testing.assert_array_equal(run["down"] & stopped, down)
            np.testing.assert_array_equal(np.isfinite(run["walls"][:, :, 0]) & stopped, t == trigger)
            if run["command"][stopped].any() or run["asleep"][stopped].any():
                raise ValueError("moving or lying during the recheck")
        if blank["seen"][down].any():
            raise ValueError("blank provided a measurement")
        np.testing.assert_array_equal((again["seen"] & down).any(axis=0), fresh)
        for k in ("pos", "yaw", "command", "asleep", "use", "seen", "target", "push", "blows", "cost"):
            np.testing.assert_array_equal(again[k][:, ~fresh], blank[k][:, ~fresh], err_msg=k)


def report(directory):
    samples = defaultdict(list)
    for r in guard_report.read(directory / "returns.tsv"):
        samples[r["check"], r["patch"], r["layout"], r["arm"]].append(r)
    summary, contrasts = [], []
    arms, seeds = recheck_return.ARMS, recheck_return.SEEDS
    for check, layouts in recheck_return.CHECKS.items():
        for patch in slip_return.PATCHES:
            groups = {}
            for layout in layouts:
                for arm in arms:
                    rows = samples.pop((check, patch, layout, arm))
                    data, counts, _ = slip_report.describe(rows, patch, layout, arm, seeds)
                    groups[layout, arm] = data
                    for k in ("trigger", "left", "from_trigger", "during", "second_readings", "paused"):
                        data[k] = np.array([int(r[k]) for r in rows])
                    for k in ("memory_x", "memory_y", "post_y", "stop", "trigger"):
                        np.testing.assert_array_equal(data[k], groups[layout, "once"][k])
                    np.testing.assert_array_equal(data["clean"], data["belly"] * (1 - data["touch"]))
                    np.testing.assert_array_equal(data["left"], data["arrived"] - data["belly"])
                    for k in ("left", "from_trigger", "during", "second_readings", "paused"):
                        counts[k] = int(data[k].sum())
                    shift = np.array([float(r["shift"]) for r in rows if r["shift"]])
                    fresh = data["second_readings"] > 0
                    if len(shift) != fresh.sum():
                        raise ValueError("missing paired target displacement")
                    counts.update(check=check, triggered=int((data["trigger"] >= 0).sum()), fresh=len(shift),
                                  moved=int((shift > 1e-9).sum()), blind=data["blind"].mean(),
                                  median_shift=np.median(shift) if len(shift) else None)
                    summary.append(counts)
                again = groups[layout, "again"]
                audit(directory / f"{check}-{layout}-{patch}", again["trigger"], again["second_readings"] > 0)
            places = {"posts": ("way", "last")}
            if "clear" in layouts:
                places["clear"] = ("clear",)
            for label, names in places.items():
                block = {a: {k: np.stack([groups[p, a][k] for p in names]) for k in METRICS} for a in arms}
                for i, base in enumerate(arms[:-1]):
                    for row in guard_report.paired(block, METRICS, arms=arms[i + 1:], base=base):
                        contrasts.append(dict(check=check, patch=patch, layout=label, base=base, **row))
    if samples:
        raise ValueError("unmatched starts")
    write(directory / "layouts.tsv", summary)
    write(directory / "contrasts.tsv", contrasts)
    print("standing", -mat_return.LIMIT / 600, "lying", -mat_return.LIMIT * forage2d.LYING_DRAIN / 600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=guard_return.LAYOUTS, default="last")
    parser.add_argument("--patch", choices=slip_return.PATCHES, default="long")
    parser.add_argument("--check", choices=recheck_return.CHECKS, default="ordinary")
    parser.add_argument("--arms", nargs=3, choices=recheck_return.ARMS, default=("once", "blank", "again"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.seeds:
        name = f"{args.check}-{args.layout}-{args.patch}"
        panels = [(args.directory / f"{name}-{a}.npz", a.title()) for a in args.arms]
        for seed in args.seeds:
            caption = f"Seed {seed}    |    {args.check}    |    {args.layout}    |    {args.patch}"
            output = args.directory / f"exp296-{name}-{seed}-{args.arms[0]}.gif"
            guard_film.compare(panels, recheck_return.SEEDS.index(seed), caption, output)
    else:
        report(args.directory)
