"""Exp284: what a down look costs when the same camera must watch for furniture."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d, guard_return, mat_return, rim_return, world2d

SEEDS = range(284000, 284512)
MODES = ("plain", "full", "dual", "tilt", "blank", "glance")


class Gaze(rim_return.PixelTrial):
    def __init__(self, n, mode, slip, table):
        super().__init__(n, 50, slip, table)
        self.mode = mode
        self.brief = mode in ("glance", "blank")
        if mode in ("plain", "full"):
            self.arm = "L"

    def down(self, t):
        return super().down(t) & (not self.brief or t <= self.start + 3)

    def forward(self, t):
        return super().forward(t) | (self.brief & (t >= self.start + 5))

    def view(self, t, view):
        if self.mode == "blank":
            view[0][self.down(t)] = False
        return super().view(t, view)

    def act(self, t, local, vector, command):
        if not self.brief:
            return super().act(t, local, vector, command)
        x = vector[:, 0] - forage2d.CAMERA_X
        stop = local & (self.start < 0) & (x >= 0.18) & (x <= 0.38)
        self.start[stop] = t
        command[(self.start >= 0) & (t < self.start + 5)] = (0., 0., 0., -1.)


class Scene(guard_return.Scene):
    def __init__(self, seeds, layout, trial):
        super().__init__(seeds, layout, "plain" if trial.mode == "plain" else "full")
        self.trial = trial

    def act(self, t, odom, heading, asleep, command):
        if self.trial.mode != "dual":
            self.walls[~self.trial.forward(t)] = np.nan
        super().act(t, odom, heading, asleep, command)

    def walked(self, t, body, asleep, yaw, before):
        lost = None
        if self.trial.remaining.any():
            lost = slip_step(self.trial, body, asleep, before)
        return super().walked(t, body, asleep, yaw, before, lost)


def slip_step(trial, body, asleep, before):
    """Shorten the free step, then resolve contact. Motion already blocked in the trial step is not slip."""
    free = body.pos.copy()
    hit = (body.impact >= 0.) & ~asleep
    if hit.any():
        # move clips position but leaves gait velocity intact, in the frame after turning.
        free[hit] = before[hit] + world2d.DT * forage2d.turned(body.velocity[hit, 1:], body.heading[hit])
    proposed = free.copy()
    trial.slide(before, proposed, np.array([3., 0.]))
    lost = free - proposed
    unchanged = ~np.any(lost, axis=1)
    if not unchanged.all():
        old, impact = body.pos, body.impact.copy()
        body.resolve(proposed, (proposed - before) / world2d.DT)
        body.pos[unchanged] = old[unchanged]
        body.impact[unchanged] = impact[unchanged]
    return lost


def returns(seeds, layout, mode, slip, table):
    trial = Gaze(len(seeds), mode, slip, table)
    scene = Scene(seeds, layout, trial)
    track = mat_return.attempt("local", 1., seeds, trial=trial, scene=scene)
    track["start"] = trial.start
    track["down"] = np.stack([trial.down(t) for t in range(mat_return.LIMIT)])
    rows = guard_return.score(seeds, layout, mode, scene, track)
    for i, r in enumerate(rows):
        r.update(slip=int(slip), stop=int(trial.start[i]), lost=0.65 * (0.40 - trial.remaining[i]) if slip else 0.,
                 readings=int((track["seen"][:, i] & track["down"][:, i]).sum()),
                 blind=int((~np.isfinite(track["walls"][:, i, 0]) & ~track["asleep"][:, i]).sum()))
    return rows, track


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="exp281 measurements.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not forage2d.WALL_LENS or not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_WALL_LENS=1 SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    rows = []
    for slip in (0, 1):
        for layout in guard_return.LAYOUTS:
            for mode in MODES:
                sample, track = returns(SEEDS, layout, mode, slip, table)
                np.savez_compressed(args.out / f"{layout}-{slip}-{mode}.npz", **track)
                rows.extend(sample)
                print(slip, layout, mode, {k: sum(r[k] for r in sample) for k in ("touch", "belly", "clean")})
    write(args.out / "returns.tsv", rows)
