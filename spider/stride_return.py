"""Exp293: the value of measuring a completed step, without correcting scale or heading."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import bridge_return, gaze_return, guard_return, mat_return, slip_return

SEEDS = range(293000, 293512)
ARMS = {"walk": None, "walk_meter": "meter", "glance": None, "meter": "meter",
        "half": "half", "through": "through", "restart": "restart"}


class Meter:
    """A simulator-only intervention between contact resolution and the odometer."""

    def __init__(self, n, mode):
        if mode not in ("meter", "half", "through", "restart"):
            raise ValueError(mode)
        self.mode = mode
        self.change = np.zeros((mat_return.LIMIT, n))

    def __call__(self, t, start, predicted, actual):
        if self.mode == "meter":
            step = actual
        elif self.mode == "half":
            step = (predicted + actual) * 0.5
        else:
            resumed = (start >= 0) & (t >= start + gaze_return.PAUSE)
            use = resumed if self.mode == "restart" else ~resumed
            step = np.where(use[:, None], actual, predicted)
        self.change[t] += np.linalg.norm(step - predicted, axis=1)
        return step


def compare(seeds, layout, name, table, directory):
    rows = []
    for arm, mode in ARMS.items():
        view = "full" if arm.startswith("walk") else "glance_hold"
        meter = Meter(len(seeds), mode) if mode else None
        sample, track = slip_return.approach(seeds, layout, name, table, view, arm, meter=meter)
        if arm == "glance":
            ordinary = track
        elif arm == "meter":
            measured = track
        elif arm == "restart":
            bridge_return.same_pause(ordinary, track)
        elif arm == "through":
            bridge_return.same_pause(measured, track)
        changes = meter.change if meter else np.zeros_like(track["loss"])
        track["correction"] = changes
        first = np.where((changes > 0).any(axis=0), (changes > 0).argmax(axis=0), -1)
        for i, row in enumerate(sample):
            row.update(corrected=int(first[i]), correction=changes[:, i].sum(),
                       touched_belly=row["belly"] - row["clean"], first_hit=None)
            if row["touch"]:
                row["first_hit"] = int(np.flatnonzero(track["push"][:, i])[0])
        np.savez_compressed(directory / f"{layout}-{name}-{arm}.npz", **track)
        rows.extend(sample)
        print(name, layout, arm, {k: sum(r[k] for r in sample) for k in ("touch", "belly", "clean")})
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
    for patch in slip_return.PATCHES:
        for layout in guard_return.LAYOUTS:
            results.extend(compare(SEEDS, layout, patch, table, args.out))
    write(args.out / "returns.tsv", results)
