"""Exp292: move or lengthen the patch of lost translation without telling the controller."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import bridge_return, gaze_return, guard_return, stop_return

SEEDS = range(292000, 292512)
PATCHES = {"dry": (0.70, 0.), "original": (0.70, 0.40), "late": (0.40, 0.40), "long": (0.70, 0.88)}
ARMS = {"forward": "full", "blank": "blank_hold", "precise": "glance_hold", "glance": "glance_hold"}


def lost_at_reading(track):
    """The reading precedes the step at the same time. The loss log includes that step."""
    last = np.where(track["down"] & track["seen"], track["time"], -1).max(axis=0)
    loss = track["loss"]
    before = np.where(last > 0, loss[np.maximum(last - 1, 0), np.arange(len(last))], 0.)
    return last, before


def approach(seeds, layout, name, table, mode, arm, *, deadline=True, meter=None, scene_type=gaze_return.Scene,
             trial=None):
    patch = PATCHES[name]
    stop = stop_return.rule(*stop_return.RULES["face10"]) if deadline else None
    sample, track = gaze_return.returns(seeds, layout, mode, patch[1] > 0., table, guard="narrow",
                                        local_stop=stop, at_expiry=deadline, patch=patch, meter=meter,
                                        scene_type=scene_type, trial=trial)
    entry = stop_return.first_overlap(track)
    last, before = lost_at_reading(track)
    for i, r in enumerate(sample):
        measured = last[i] >= 0
        r.update(arm=arm, patch=name, entry=int(entry[i]), arrived=int(entry[i] >= 0),
                 last_down=int(last[i]) if measured else None, before_reading=before[i] if measured else None,
                 after_reading=r["lost"] - before[i] if measured else None)
    return sample, track


def compare(seeds, layout, name, table, directory):
    rows = []
    for arm, mode in ARMS.items():
        sample, track = approach(seeds, layout, name, table, mode, arm, deadline=arm != "precise")
        if arm == "blank":
            blank = track
        if arm == "precise":
            precise = track
        if arm == "glance":
            bridge_return.same_pause(blank, track, same_readings=False)
            stop_return.same_approach(precise, track)
        np.savez_compressed(directory / f"{layout}-{name}-{arm}.npz", **track)
        rows.extend(sample)
        print(name, layout, arm, {k: sum(r[k] for r in sample) for k in ("touch", "belly", "clean", "pad15")})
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
    for patch in PATCHES:
        for layout in guard_return.LAYOUTS:
            results.extend(compare(SEEDS, layout, patch, table, args.out))
    write(args.out / "returns.tsv", results)
