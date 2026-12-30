"""Exp280: the same local mat return with or without a post, recording physical contacts separately."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import forage2d, mat_return, step_guard, world2d
from spider.landing import overlap

SEEDS = range(280000, 280512)
LAYOUTS = {"clear": 0., "way": 1.5, "last": 2.7}
ARMS = ("plain", "echo", "full")
MEMORY_SEEDS = range(285000, 285512)
MEMORY_ARMS = ("plain", "full", "long", "span")
SELECTIVE_SEEDS = range(287000, 287512)
SELECTIVE_ARMS = ("plain", "full", "long", "narrow", "outside")


class Scene:
    def __init__(self, seeds, layout, arm):
        n = len(seeds)
        offsets = np.array([np.random.default_rng([s, 280]).uniform(size=2) for s in seeds])
        y = np.where(offsets[:, 0] < 0.5, -1., 1.) * (0.12 + 0.24 * offsets[:, 1])
        self.posts = np.column_stack((np.full(n, LAYOUTS[layout]), y))[:, None]
        self.radii = np.full((n, 1), 0. if layout == "clear" else 0.025)
        self.arena = np.full(n, 16.), self.posts, self.radii
        self.camera = forage2d.CameraErrors(seeds, self.arena[0])
        self.rng = np.random.default_rng([seeds[0], n, 280])
        self.guard = None if arm == "plain" else step_guard.StepGuard(arm)
        self.previous = np.zeros((n, 3))
        self.stalled = np.zeros(n)
        self.hit = np.zeros(n, bool)
        self.log = {k: np.zeros((mat_return.LIMIT, n)) for k in ("push", "near_push", "blows", "changed", "echo")}
        self.log["command"] = np.zeros((mat_return.LIMIT, n, 3))
        self.log["walls"] = np.zeros((mat_return.LIMIT, n, forage2d.WALL_RAYS))

    def observe(self, body):
        self.echo = body.sense()
        self.walls = forage2d.wall_ranges(body, self.rng, True, self.camera, sector=9)
        return self.echo

    def constraints(self, t, odom, heading, asleep):
        return self.guard.observe(t, odom, heading, self.echo, self.walls, self.previous, awake=~asleep)

    def act(self, t, odom, heading, asleep, command):
        proposed = command[:, :3].copy()
        if self.guard:
            points, stop = self.constraints(t, odom, heading, asleep)
            step_guard.apply(command, self.previous, points, stop)
        self.log["echo"][t] = self.echo
        self.log["walls"][t] = self.walls
        self.log["command"][t] = command[:, :3]
        self.log["changed"][t] = np.any(proposed != command[:, :3], axis=1) & ~asleep
        self.previous[:] = command[:, :3]
        self.previous[asleep] = 0.

    def walked(self, t, body, asleep, yaw, before, lost=None):
        """Scorer and simulated odometry only. A newly blocked body still counts its attempted travel."""
        step = body.pos - before
        hit = (body.impact >= 0.) & ~asleep
        near = np.linalg.norm(body.pos - [3., 0.], axis=1) < 0.40
        self.log["push"][t] += hit * world2d.DT
        self.log["near_push"][t] += (near & hit) * world2d.DT
        self.log["blows"][t] += hit & ~self.hit & (body.impact >= forage2d.HIT_SPEED)
        self.hit = hit
        free = body.velocity[:, 1:] * world2d.DT
        held = hit & (np.linalg.norm(step, axis=1) < 0.30 * np.linalg.norm(free, axis=1))
        self.stalled = np.where(held, self.stalled + world2d.DT, 0.)
        blind = held & (self.stalled <= 2.2)
        if lost is not None:
            step += lost
        step[blind] = forage2d.turned(free[blind], yaw[blind])
        return step


def returns(seeds, layout, arm):
    scene = Scene(seeds, layout, arm)
    track = mat_return.attempt("local", 1., seeds, scene=scene)
    return score(seeds, layout, arm, scene, track), track


def score(seeds, layout, arm, scene, track):
    track.update(scene.log, posts=scene.posts, radii=scene.radii)
    vector = forage2d.turned([3., 0.] - track["pos"][-1], -track["yaw"][-1])
    rows = list(mat_return.score(track, arm, 1., seeds))
    for i, r in enumerate(rows):
        push = track["push"][:, i].sum()
        near_push = track["near_push"][:, i].sum()
        belly = r["lay"] is not None and overlap(vector[i]) >= 0.
        r.update(layout=layout, post_y=scene.posts[i, 0, 1], changed=int(track["changed"][:, i].sum()),
                 touch=int(push > 0.), push=round(push, 1), blows=int(track["blows"][:, i].sum()),
                 near_touch=int(near_push > 0.), near_push=round(near_push, 1),
                 belly=int(belly), clean=int(belly and push == 0.))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--memory", action="store_true", help="exp285: compare points and bounds with one lens")
    modes.add_argument("--selective", action="store_true", help="exp287: extend only narrow groups of sectors")
    args = parser.parse_args()
    if not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")
    if (args.memory or args.selective) and not forage2d.WALL_LENS:
        parser.error("the memory comparisons need SPIDER_WALL_LENS=1")
    seeds, arms = (MEMORY_SEEDS, MEMORY_ARMS) if args.memory else (SEEDS, ARMS)
    if args.selective:
        seeds, arms = SELECTIVE_SEEDS, SELECTIVE_ARMS
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for layout in LAYOUTS:
        for arm in arms:
            sample, track = returns(seeds, layout, arm)
            np.savez_compressed(args.out / f"{layout}-{arm}.npz", **track)
            rows.extend(sample)
            print(layout, arm, {k: sum(r[k] for r in sample) for k in ("touch", "belly", "clean", "blows")})
    write(args.out / "returns.tsv", rows)


if __name__ == "__main__":
    main()
