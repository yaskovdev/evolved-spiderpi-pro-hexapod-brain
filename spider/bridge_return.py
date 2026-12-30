"""Exp291: can the last camera points survive one deliberate interruption of sight?"""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import gaze_return, guard_return, mat_return

SEEDS = range(291000, 291512)
ARMS = ("forward", "glance", "bridge", "extended")


def same_pause(reference, track, *, same_readings=True):
    """The first possible changed movement is at restart. No pause means the entire walk must match."""
    np.testing.assert_array_equal(track["start"], reference["start"])
    start = track["start"]
    time = track["time"]
    resume = start + gaze_return.PAUSE
    mask = (start < 0) | (time <= resume)
    targets = ("seen", "use", "target", "held", "asleep") if same_readings else ()
    for k in ("pos", "yaw", "echo", "walls", "down", *targets):
        np.testing.assert_array_equal(track[k][mask], reference[k][mask], err_msg=k)
    mask = (start < 0) | (time < resume)
    for k in ("command", "push", "blows", "cost"):
        np.testing.assert_array_equal(track[k][mask], reference[k][mask], err_msg=k)
    if "loss" in track:
        np.testing.assert_array_equal(track["loss"][mask], reference["loss"][mask])


def phases(track, reference):
    start, time, push = track["start"], track["time"], track["push"]
    pause = (start >= 0) & (time >= start) & (time < start + gaze_return.PAUSE)
    before = (start >= 0) & (time < start)
    after = (start >= 0) & (time >= start + gaze_return.PAUSE)
    contact = push > 0
    pre_hit = (contact & (before | pause)).any(axis=0)
    after_hit = (contact & after).any(axis=0)
    metrics = dict(no_pause=start < 0, prior_hit=pre_hit, new_hit=after_hit & ~pre_hit,
                   repeat_hit=after_hit & pre_hit, unpaused_hit=contact.any(axis=0) & (start < 0),
                   pre_checks=(before & (track["changed"] > 0)).sum(axis=0))
    for k, mask in (("before", before), ("during", pause), ("after", after), ("unpaused", start < 0)):
        metrics[k] = np.round((push * mask).sum(axis=0), 1)
    # Count changes only before either controller pauses. Different pause times are not different steps.
    metrics["pre_diff"] = np.zeros(len(start), int)
    if reference is not None:
        first = np.where(start < 0, mat_return.LIMIT, start)
        other = reference["start"]
        first = np.minimum(first, np.where(other < 0, mat_return.LIMIT, other))
        diff = np.any(track["command"] != reference["command"], axis=-1)
        metrics["pre_diff"] = (diff & (time < first)).sum(axis=0)
    return metrics


def compare(seeds, layout, slip, table, directory):
    rows = []
    reference = None
    for arm in ARMS:
        mode = "full" if arm == "forward" else "glance_hold"
        guard = "narrow" if arm in ("forward", "glance") else arm
        sample, track = gaze_return.returns(seeds, layout, mode, slip, table, guard=guard)
        if arm == "glance":
            reference = track
        elif arm == "bridge":
            same_pause(reference, track)
        timing = phases(track, reference)
        for i, row in enumerate(sample):
            row.update(arm=arm, timeout=int(row["lay"] is None))
            for key, values in timing.items():
                row[key] = float(values[i]) if values.dtype.kind == "f" else int(values[i])
        np.savez_compressed(directory / f"{layout}-{slip}-{arm}.npz", **track)
        rows.extend(sample)
        print(layout, slip, arm, {k: sum(r[k] for r in sample) for k in ("touch", "new_hit", "clean", "pre_diff")})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="exp281 measurements.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    gaze_return.check_camera(parser)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    results = []
    for slip in (0, 1):
        for layout in guard_return.LAYOUTS:
            results.extend(compare(SEEDS, layout, slip, table, args.out))
    write(args.out / "returns.tsv", results)
