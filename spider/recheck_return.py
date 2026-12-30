"""Exp296: a second stationary look versus the same pause or just carrying the local point."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import bridge_return, gaze_return, guard_return, mat_return, post_return, slip_return
from spider.gaze_return import PAUSE

SEEDS = range(296000, 296512)
ARMS = ("once", "carry", "blank", "again")
CHECKS = {"ordinary": tuple(guard_return.LAYOUTS), "room": ("way", "last")}


class Recheck(gaze_return.Gaze):
    def __init__(self, n, choice, slip, table):
        super().__init__(n, "glance_hold", slip, table)
        if choice not in ARMS:
            raise ValueError(choice)
        self.choice = choice
        self.trigger = np.full(n, -1)
        self.pauses = choice in ("blank", "again")

    def deadlines(self):
        first, end = super().deadlines()
        extra = (self.choice != "once") & (self.trigger >= 0) & (self.last_seen <= self.trigger)
        return first, end + PAUSE * extra

    def paused(self, t):
        return self.pauses & (self.trigger >= 0) & (t >= self.trigger) & (t < self.trigger + PAUSE)

    def down(self, t):
        return super().down(t) | (self.paused(t) & (t >= self.trigger + 2) & (t <= self.trigger + 3))

    def forward(self, t):
        # The frame at the decision to pause has already been acquired.
        return super().forward(t) & ~(self.paused(t) & (t > self.trigger))

    def view(self, t, view):
        if self.choice == "blank":
            view[0][self.paused(t)] = False
        return super().view(t, view)

    def act(self, t, local, vector, command):
        super().act(t, local, vector, command)
        if t + PAUSE < mat_return.LIMIT:
            eligible = local & (self.trigger < 0) & (self.start >= 0) & (t > self.start + PAUSE)
            self.trigger[eligible & (self.expiring | (np.linalg.norm(vector, axis=1) <= 0.20))] = t
        command[self.paused(t)] = (0., 0., 0., -1.)


def same_until_choice(once, track, trigger):
    for k in ("posts", "radii", "memory", "time", "start"):
        np.testing.assert_array_equal(track[k], once[k], err_msg=k)
    end = np.where(trigger < 0, mat_return.LIMIT, trigger)
    before = track["time"] < end
    through = track["time"] <= end
    for k in ("pos", "yaw", "walls", "echo", "down", "seen", "use", "target", "held"):
        np.testing.assert_array_equal(track[k][through], once[k][through], err_msg=k)
    for k in ("asleep", "command", "changed", "cost", "push", "blows", "loss"):
        np.testing.assert_array_equal(track[k][before], once[k][before], err_msg=k)


def compare(seeds, layout, patch, check, table, directory):
    scene = gaze_return.Scene if check == "ordinary" else partial(post_return.KnownPost, arm="room")
    for arm in ARMS:
        trial = Recheck(len(seeds), arm, patch != "dry", table)
        sample, track = slip_return.approach(seeds, layout, patch, table, "glance_hold", arm,
                                              scene_type=scene, trial=trial)
        if arm == "once":
            once, trigger = track, trial.trigger
        else:
            np.testing.assert_array_equal(trial.trigger, trigger)
            same_until_choice(once, track, trigger)
        if arm == "blank":
            blank = track
        if arm == "again":
            bridge_return.same_pause(dict(blank, start=trigger), dict(track, start=trigger), same_readings=False)
        track["second"] = trial.paused(track["time"])
        readings = track["second"] & track["down"] & track["seen"]
        first = post_return.first(readings)
        hit = post_return.first(track["push"] > 0.)
        for i, r in enumerate(sample):
            t, sight = trigger[i], first[i]
            shift = None
            if sight >= 0:
                if arm != "again" or not blank["use"][sight, i]:
                    raise ValueError("unexpected second measurement or missing comparison point")
                shift = np.linalg.norm(track["target"][sight, i] - blank["target"][sight, i])
            r.update(check=check, trigger=int(t), paused=int(trial.pauses and t >= 0),
                     second_readings=int(readings[:, i].sum()), second_seen=int(sight), shift=shift,
                     left=int(r["arrived"] and not r["belly"]), first_hit=int(hit[i]),
                     from_trigger=int(t >= 0 and hit[i] >= t),
                     during=int(t >= 0 and t <= hit[i] < t + PAUSE))
        np.savez_compressed(directory / f"{check}-{layout}-{patch}-{arm}.npz", **track)
        print(check, layout, patch, arm, {k: sum(r[k] for r in sample) for k in ("paused", "touch", "clean")})
        yield from sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="exp281 measurements.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    gaze_return.check_camera(parser)
    args.out.mkdir(parents=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    rows = []
    for check, layouts in CHECKS.items():
        for patch in slip_return.PATCHES:
            for layout in layouts:
                rows.extend(compare(SEEDS, layout, patch, check, table, args.out))
    write(args.out / "returns.tsv", rows)
