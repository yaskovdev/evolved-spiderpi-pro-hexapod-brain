"""Exp295: separate the position of a detected post, its lifetime and the braking margin."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d, gaze_return, guard_return, mat_return, slip_return, step_guard, stride_return, world2d

SEEDS = stride_return.SEEDS
CONTROLS = ("glance", "meter")
ARMS = ("active", "keep", "room")


class KnownPost(gaze_return.Scene):
    """Oracle for the one-post experiment only. Do not change what the camera and sonar report."""

    def __init__(self, seeds, layout, trial, guard, meter, *, arm):
        super().__init__(seeds, layout, trial, guard, meter)
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.found = np.zeros(len(seeds), bool)
        self.log["active"] = np.zeros((mat_return.LIMIT, len(seeds)), bool)
        self.log["supplied"] = np.zeros_like(self.log["active"])

    def observe(self, body):
        self.vector = forage2d.turned(self.posts[:, 0] - body.pos, -body.heading)
        return super().observe(body)

    def constraints(self, t, odom, heading, asleep):
        points, stop = super().constraints(t, odom, heading, asleep)
        active = (points[:, :, 2] > 0.).any(axis=1)
        self.found |= active
        supplied = (active if self.arm == "active" else self.found) & ~asleep & (self.radii[:, 0] > 0.)
        self.log["active"][t] = active
        self.log["supplied"][t] = supplied
        radius = step_guard.RADIUS if self.arm == "room" else world2d.RADIUS
        disc = np.zeros((len(odom), 1, 3))
        disc[supplied, 0, :2] = self.vector[supplied]
        disc[supplied, 0, 2] = radius + self.radii[supplied, 0]
        return disc, stop


def first(mask):
    return np.where(mask.any(axis=0), mask.argmax(axis=0), -1)


def check(track, control, arm, clear):
    for k in ("posts", "radii", "memory", "time"):
        np.testing.assert_array_equal(track[k], control[k], err_msg=k)
    available = track["active"]
    if arm != "active":
        available = np.logical_or.accumulate(available, axis=0)
    np.testing.assert_array_equal(track["supplied"], available & ~track["asleep"] & (not clear))
    if clear:
        for k in control:
            np.testing.assert_array_equal(track[k], control[k], err_msg=k)
    different = first((track["command"] != control["command"]).any(axis=2))
    end = np.where(different < 0, mat_return.LIMIT, different)
    # At the first changed decision the robot has already seen the original frame.
    for k in ("pos", "yaw", "echo", "walls", "down", "seen", "use", "target", "held", "asleep",
              "command", "changed", "push", "blows", "cost", "loss", "correction"):
        after = k in ("command", "changed", "push", "blows", "cost", "loss", "correction")
        mask = track["time"] <= end - int(after)
        np.testing.assert_array_equal(track[k][mask], control[k][mask], err_msg=k)
    if not ((different < 0) | track["supplied"][different, np.arange(len(end))]).all():
        raise ValueError("changed command without a known post")
    return different


def compare(directory, prior, layout, patch, base, table):
    with np.load(prior / f"{layout}-{patch}-{base}.npz") as data:
        control = dict(data)
    for arm in ARMS:
        meter = stride_return.Meter(len(SEEDS), "meter") if base == "meter" else None
        rows, track = slip_return.approach(SEEDS, layout, patch, table, "glance_hold", arm,
                                           meter=meter, scene_type=partial(KnownPost, arm=arm))
        track["correction"] = meter.change if meter else np.zeros_like(track["loss"])
        different = check(track, control, arm, layout == "clear")
        hit = first(track["push"] > 0.)
        seen = first(track["active"])
        for i, r in enumerate(rows):
            t = hit[i]
            r.update(base=base, first_hit=int(t), first_active=int(seen[i]), different=int(different[i]),
                     before_change=int(t >= 0 and (different[i] < 0 or t < different[i])),
                     no_evidence=int(t >= 0 and (seen[i] < 0 or t < seen[i])),
                     supplied_at_hit=int(t >= 0 and track["supplied"][t, i]))
        np.savez_compressed(directory / f"{layout}-{patch}-{base}-{arm}.npz", **track)
        print(layout, patch, base, arm, {k: sum(r[k] for r in rows) for k in ("touch", "belly", "clean")})
        yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("prior", type=Path, help="scored exp293 directory")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    gaze_return.check_camera(parser)
    args.out.mkdir(parents=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    results = []
    for patch in slip_return.PATCHES:
        for layout in guard_return.LAYOUTS:
            for base in CONTROLS:
                results.extend(compare(args.out, args.prior, layout, patch, base, table))
    write(args.out / "returns.tsv", results)
