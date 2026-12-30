"""One return, no map corrections (exp273). Use --help for the required camera settings."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from numba import njit

from spider import fast_reflex, forage2d, world2d
from spider.local_mat import LocalMat

SEEDS = range(273000, 273256)
ARMS = ("memory", "visible", "local", "random")
LIMIT = 60


@njit(cache=True)
def approach(vector, facing, heading, state, echo=None):
    """The digest teacher on a direct path. No grid, identity, true pose or true distance."""
    command = np.zeros((len(vector), 4))
    for i in range(len(vector)):
        x = np.zeros(31)
        d = math.hypot(vector[i, 0], vector[i, 1])
        angle = math.atan2(vector[i, 1], vector[i, 0]) - heading[i]
        x[1], x[2], x[8], x[9] = 1., 1., 1., min(1., d / 4)
        if echo is not None:
            x[1] = echo[i] / world2d.SONAR_MAX
        x[10], x[11] = math.sin(angle), math.cos(angle)
        x[12] = fast_reflex.wrap(facing[i] - heading[i]) / math.pi
        x[21], x[22], x[23] = x[10], x[11], x[9]
        fast_reflex.teach(x, 21, 29, state[i], command[i])
    return command


def attempt(arm, error, seeds=SEEDS, *, trial=None, scene=None, local_stop=None):
    n = len(seeds)
    samples = np.array([np.random.default_rng([seed, 273]).standard_normal(2) for seed in seeds])
    angles = np.array([np.random.default_rng([seed, 274]).uniform(-math.pi, math.pi, 2) for seed in seeds])
    scale = 1 + 0.05 * samples[:, 0]
    bias = np.radians(0.02 * samples[:, 1])
    mat = np.tile([3., 0.], (n, 1))
    loose = mat + error * np.column_stack((np.cos(angles[:, 0]), np.sin(angles[:, 0])))
    if arm == "random":
        loose = forage2d.turned(loose, angles[:, 1])
    original_face = np.arctan2(loose[:, 1], loose[:, 0])
    arena = (np.full(n, 16.), np.zeros((n, 1, 2)), np.zeros((n, 1))) if scene is None else scene.arena
    body = world2d.Discs(seeds, 1, robust=True, arena=arena, real=True)
    rng = np.random.default_rng([seeds[0], 273, n])
    odom, heading = body.pos.copy(), body.heading.copy()
    state = fast_reflex.tutor_state(n, lie_within=0.02)
    tracker = LocalMat(n)
    asleep = np.zeros(n, bool)
    empty = np.zeros((n, 1), bool)
    track = []
    for t in range(LIMIT):
        view = forage2d.camera(body, mat[:, None], np.zeros((n, 1, 2)), empty, rng,
                               mat_near=trial.near(t) if trial is not None else None)
        if trial is not None:
            view = trial.view(t, view)
        seen, bearing, distance, _ = forage2d.told_sight(view, rng)
        seen = seen & ~asleep
        local = tracker.update(dict(time=t, pos=odom, heading=heading, seen=seen, bearing=bearing,
                                    distance=distance, asleep=asleep), False)
        use = np.zeros(n, bool) if arm == "memory" else seen if arm == "visible" else tracker.valid
        if trial is not None:
            local, use = trial.finish(t, odom, heading, seen, bearing, distance, local, use)
        target = np.where(use[:, None], local, loose - odom)
        echo = scene.observe(body) if scene is not None else None
        command = approach(target, np.where(use, tracker.face, original_face), heading, state, echo)
        if local_stop is not None:
            # An earlier local stop can neither change the approach nor relax the remote mark's rule.
            command[use & local_stop(local, tracker.face - heading), 3] = 1.
        if trial is not None:
            trial.act(t, use & ~asleep, forage2d.turned(target, -heading), command)
        asleep = asleep | (command[:, 3] > 0)
        command[asleep, :3] = 0.
        if scene is not None:
            scene.act(t, odom, heading, asleep, command)
        track.append(dict(time=np.full(n, t), pos=body.pos.copy(), yaw=body.heading.copy(), seen=seen,
                          asleep=asleep, use=use, target=body.pos + forage2d.turned(target, body.heading - heading),
                          cost=np.where(asleep, forage2d.LYING_DRAIN, forage2d.drain(command)) / 600))
        for _ in range(round(1 / world2d.DT)):
            before, yaw = body.pos.copy(), body.heading.copy()
            body.move(command[:, :3])
            body.pos[asleep], body.heading[asleep], body.velocity[asleep] = before[asleep], yaw[asleep], 0.
            if scene is None:
                step = body.pos - before
            else:
                step = scene.walked(t, body, asleep, yaw, before)
            odom += scale[:, None] * forage2d.turned(step, heading - yaw)
            if trial is not None and scene is None:
                trial.slide(before, body.pos, mat)
            heading += body.heading - yaw + bias * world2d.DT * ~asleep
    return dict(memory=loose, **{k: np.stack([s[k] for s in track]) for k in track[0]})


def score(track, arm, error, seeds=SEEDS):
    gap = np.linalg.norm(track["pos"] - [3., 0.], axis=-1)
    for i, seed in enumerate(seeds):
        looks = np.flatnonzero(track["seen"][:, i])
        lying = np.flatnonzero(track["asleep"][:, i])
        lay = int(lying[0]) if len(lying) else None
        landing = gap[lay, i] if lay is not None else None
        seconds = max(0, len(lying) - int(forage2d.SIT))
        took = seconds / 120 if seconds and landing < 0.15 else 0.
        spent = track["cost"][:, i].sum()
        yield dict(seed=seed, arm=arm, error=error, memory_x=track["memory"][i, 0], memory_y=track["memory"][i, 1],
                   first=int(looks[0]) if len(looks) else None, last=int(looks[-1]) if len(looks) else None,
                   looks=len(looks), reached=int(gap[:, i].min() < 0.15), lay=lay, miss=landing,
                   pad15=int(lay is not None and landing < 0.15), pad3=int(lay is not None and landing < 0.03),
                   charged=int(took > 0), spent=spent, taken=took, energy=took - spent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for error in (0., 0.5, 1., 1.5):
        for arm in ARMS:
            track = attempt(arm, error)
            group = list(score(track, arm, error))
            rows.extend(group)
            if error == 1.:
                np.savez_compressed(args.out / f"{arm}.npz", **track)
            seen = [r for r in group if r["looks"]]
            print(error, arm, "saw", len(seen), "reached", sum(r["reached"] for r in group),
                  "lay within 15 cm / 3 cm after seeing", sum(r["pad15"] for r in seen), sum(r["pad3"] for r in seen))
    with (args.out / "attempts.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
