"""Exp284, exp286 and exp290: what a down look costs in forward vision and local memory."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d, guard_return, local_mat, mat_return, rim_return, world2d

SEEDS = range(284000, 284512)
MODES = ("plain", "full", "dual", "tilt", "blank", "glance")
PAUSE = 5


def batch(grace):
    if grace:
        return ("full", "blank", "glance", "blank_hold", "glance_hold"), range(286000, 286512)
    return MODES, SEEDS


class Gaze(rim_return.PixelTrial):
    def __init__(self, n, mode, slip, table):
        super().__init__(n, 50, slip, table)
        self.mode = mode.removesuffix("_hold")
        self.brief = self.mode in ("glance", "blank")
        self.grace = mode.endswith("_hold")
        self.last_seen = np.full(n, -1)
        if self.grace:
            self.held = np.zeros((mat_return.LIMIT, n), bool)
        if self.mode in ("plain", "full"):
            self.arm = "L"

    def down(self, t):
        return super().down(t) & (not self.brief or t <= self.start + 3)

    def forward(self, t):
        return super().forward(t) | (self.brief & (t >= self.start + PAUSE))

    def view(self, t, view):
        if self.mode == "blank":
            view[0][self.down(t)] = False
        return super().view(t, view)

    def deadlines(self):
        end = self.last_seen + local_mat.WINDOW + PAUSE * (self.grace & (self.last_seen <= self.start))
        return end, end

    def finish(self, t, pos, heading, seen, bearing, distance, local, use):
        self.last_seen[seen] = t
        first, end = self.deadlines()
        self.expiring = (self.last_seen >= 0) & ((t == first) | (t == end))
        if not self.grace:
            return local, use
        self.point[use] = pos[use] + local[use]
        # Keep the last estimate in odometry, not a frozen body vector. A new view cancels the extension.
        carry = ~use & (self.last_seen >= 0) & (t > self.last_seen + local_mat.WINDOW) & (t <= end)
        self.held[t] = carry
        return np.where(carry[:, None], self.point - pos, local), use | carry

    def act(self, t, local, vector, command):
        if not self.brief:
            return super().act(t, local, vector, command)
        if self.grace:
            self.held[t] &= local
        x = vector[:, 0] - forage2d.CAMERA_X
        stop = local & (self.start < 0) & (x >= 0.18) & (x <= 0.38)
        self.start[stop] = t
        command[(self.start >= 0) & (t < self.start + PAUSE)] = (0., 0., 0., -1.)


class Scene(guard_return.Scene):
    def __init__(self, seeds, layout, trial, guard="full", meter=None):
        extend = guard in ("bridge", "extended")
        kind = "narrow" if extend else guard
        super().__init__(seeds, layout, "plain" if trial.mode == "plain" else kind)
        if extend and self.guard is not None:
            self.guard.extend_narrow(PAUSE, trial.start if guard == "bridge" else None)
        self.trial = trial
        self.meter = meter

    def act(self, t, odom, heading, asleep, command):
        if self.trial.mode != "dual":
            self.walls[~self.trial.forward(t)] = np.nan
        super().act(t, odom, heading, asleep, command)

    def walked(self, t, body, asleep, yaw, before):
        lost = None
        if self.trial.remaining.any():
            lost = slip_step(self.trial, body, asleep, before)
        if "loss" in self.log:
            self.log["loss"][t] = self.trial.lost
        step = super().walked(t, body, asleep, yaw, before, lost)
        if self.meter is not None:
            step = self.meter(t, self.trial.start, step, body.pos - before)
        return step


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


def returns(seeds, layout, mode, slip, table, *, guard="full", local_stop=None, at_expiry=False, patch=None,
            meter=None, scene_type=Scene, trial=None):
    if trial is None:
        trial = Gaze(len(seeds), mode, slip, table)
    scene = scene_type(seeds, layout, trial, guard, meter)
    if patch is not None:
        if bool(slip) != (patch[1] > 0.):
            raise ValueError("patch length must agree with the slip condition")
        trial.set_patch(*patch)
        scene.log["loss"] = np.zeros((mat_return.LIMIT, len(seeds)))

    def last_chance(vector, turn):
        return trial.expiring & local_stop(vector, turn)

    track = mat_return.attempt("local", 1., seeds, trial=trial, scene=scene,
                               local_stop=last_chance if at_expiry else local_stop)
    track["start"] = trial.start
    track["down"] = np.stack([trial.down(t) for t in range(mat_return.LIMIT)])
    if trial.grace:
        track["held"] = trial.held
    rows = guard_return.score(seeds, layout, mode, scene, track)
    lost = trial.lost
    for i, r in enumerate(rows):
        r.update(slip=int(slip), stop=int(trial.start[i]), lost=lost[i],
                 readings=int((track["seen"][:, i] & track["down"][:, i]).sum()),
                 blind=int((~np.isfinite(track["walls"][:, i, 0]) & ~track["asleep"][:, i]).sum()))
    return rows, track


def check_camera(parser):
    if not forage2d.WALL_LENS or not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_WALL_LENS=1 SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="exp281 measurements.npz")
    parser.add_argument("out", type=Path)
    parser.add_argument("--grace", action="store_true", help="exp286: allow five seconds after an empty glance")
    args = parser.parse_args()
    check_camera(parser)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    modes, seeds = batch(args.grace)
    rows = []
    for slip in (0, 1):
        for layout in guard_return.LAYOUTS:
            for mode in modes:
                sample, track = returns(seeds, layout, mode, slip, table)
                if args.grace:
                    for i, row in enumerate(sample):
                        row["held_steps"] = int(track["held"][:, i].sum()) if "held" in track else 0
                np.savez_compressed(args.out / f"{layout}-{slip}-{mode}.npz", **track)
                rows.extend(sample)
                print(slip, layout, mode, {k: sum(r[k] for r in sample) for k in ("touch", "belly", "clean")})
    write(args.out / "returns.tsv", rows)
