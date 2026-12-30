"""Exp277: pay for a second view, or measure before losing sight, in exp273's open approach."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import mat_detector as eye
from robot.mat_replay import write
from spider import forage2d, mat_return, mat_slam
from spider.landing import overlap

ARMS = ("L", "P", "M", "C", "D", "D45", "D55")
FIRST, BATCH, BATCHES = 277000, 256, 4
HEIGHT, DOWN = 0.39, math.radians(50)
SLIP_LOSS = 0.65


def tilted(view, down, pitch):
    """The world projects with the actual angle. The detector always supposes 50 degrees."""
    seen, angle, distance, which = view
    mask = seen & down
    x, y = (distance[mask] * f(angle[mask]) for f in (np.cos, np.sin))
    u, v = eye.ground_to_image(x, y, HEIGHT, pitch)
    row, left, right = eye.CLAWS
    hidden = (v >= row) & (u >= left) & (u < right)
    seen[mask] = (u >= 0) & (u < 640) & (v >= 0) & (v < 480) & ~hidden
    a, b = eye.image_to_ground(u, v, HEIGHT, DOWN)
    angle[mask], distance[mask] = np.arctan2(b, a), np.hypot(a, b)
    return seen, angle, distance, np.where(seen, which, -1)


class Trial:
    def __init__(self, n, arm, slip):
        self.arm = arm
        self.start = np.full(n, -1)
        self.pitch = math.radians({"D45": 45, "D55": 55}.get(arm, 50))
        self.set_patch(0.70, 0.40 if slip else 0.)
        self.point = np.zeros((n, 2))
        self.count = np.ones(n, int)

    def set_patch(self, radius, length):
        self.patch_radius, self.patch_length = radius, length
        self.remaining = np.full(len(self.start), length, dtype=float)
        self.on_patch = np.zeros(len(self.start), bool)

    @property
    def lost(self):
        return SLIP_LOSS * (self.patch_length - self.remaining)

    def down(self, t):
        return (self.start >= 0) & (t >= self.start + 2) & (self.arm == "C" or self.arm.startswith("D"))

    def forward(self, t):
        return (self.start < 0) | (t <= self.start)

    def near(self, t):
        return np.where(self.down(t) & (self.arm != "C"), 0., forage2d.MAT_NEAR)[:, None]

    def view(self, t, view):
        seen, angle, distance, which = view
        after = self.start >= 0
        if self.arm in ("P", "M"):
            # P and M both walk blind afterwards. Only M reads the two stationary frames.
            seen &= ~after | ((self.arm == "M") & (t <= self.start + 2))
        elif self.arm != "L":
            seen &= self.forward(t) | self.down(t)
            return tilted(view, self.down(t), self.pitch)
        return seen, angle, distance, np.where(seen, which, -1)

    def finish(self, t, pos, heading, seen, bearing, distance, local, use):
        """P and M finish in odometry even when the rolling track would time out."""
        if self.arm not in ("P", "M"):
            return local, use
        held = self.start >= 0
        self.point[~held] = pos[~held] + local[~held]
        add = held & seen & (self.arm == "M") & (t <= self.start + 2)
        if add.any():
            vector, _ = mat_slam.reading(forage2d.CAMERA_X, heading[add], heading[add], bearing[add], distance[add])
            self.count[add] += 1
            self.point[add] += (pos[add] + vector - self.point[add]) / self.count[add, None]
        return np.where(held[:, None], self.point - pos, local), use | held

    def act(self, t, local, vector, command):
        if self.arm == "L":
            return
        ahead = vector[:, 0] - forage2d.CAMERA_X
        stop = local & (self.start < 0) & (ahead >= 0.60) & (ahead <= 0.80)
        self.start[stop] = t
        command[(self.start >= 0) & (t < self.start + 2)] = (0., 0., 0., -1.)

    def slide(self, before, pos, mat):
        """Physics only. Odometry has already counted the whole step. Keep yaw unchanged."""
        if not self.remaining.any():
            return
        self.on_patch |= np.linalg.norm(before - mat, axis=1) <= self.patch_radius
        step = pos - before
        length = np.linalg.norm(step, axis=1)
        affected = np.minimum(length, self.remaining) * self.on_patch
        pos -= step * (SLIP_LOSS * affected / np.maximum(length, 1e-12))[:, None]
        self.remaining -= affected


def returns(seeds, arm, slip, *, trial=None):
    if trial is None:
        trial = Trial(len(seeds), arm, slip)
    track = mat_return.attempt("local", 1., seeds, trial=trial)
    track["start"] = trial.start
    track["down"] = np.stack([trial.down(t) for t in range(mat_return.LIMIT)])
    vector = forage2d.turned([3., 0.] - track["pos"][-1], -track["yaw"][-1])
    rows = list(mat_return.score(track, arm, 1., seeds))
    lost = trial.lost
    for i, r in enumerate(rows):
        extra = track["seen"][:, i] & (track["time"][:, i] > trial.start[i]) & (trial.start[i] >= 0)
        r.update(slip=int(slip), stop=int(trial.start[i]), new=int(extra.sum()),
                 lost=lost[i],
                 belly=int(r["lay"] is not None and overlap(vector[i]) >= 0.))
    return rows, track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, choices=range(BATCHES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.batch is None:
        rows, track = returns(mat_return.SEEDS, "L", False)
        reference = mat_return.attempt("local", 1.)
        for key, values in reference.items():
            np.testing.assert_array_equal(track[key], values)
        write(args.out / "control.tsv", rows)
        print("exp273", sum(bool(r["looks"]) for r in rows), "sightings, hits after sight",
              [sum(r[k] for r in rows if r["looks"]) for k in ("pad15", "pad3")])
        return
    first = FIRST + args.batch * BATCH
    seeds = range(first, first + BATCH)
    rows = []
    for slip in (False, True):
        for arm in args.arms:
            sample, track = returns(seeds, arm, slip)
            rows.extend(sample)
            np.savez_compressed(args.out / f"{first}-{int(slip)}-{arm}.npz", **track)
            print(first, int(slip), arm, "belly", sum(r["belly"] for r in sample))
    write(args.out / f"{first}.tsv", rows)


if __name__ == "__main__":
    main()
