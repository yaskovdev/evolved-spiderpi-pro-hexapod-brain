"""Exp386. Transfer the frozen response to the gait, not to the recorded observations."""
import argparse
from pathlib import Path

import numpy as np

from robot import air_response as air, joint_travel, motion_replay, settle_trial
from robot.mat_replay import write
from robot.return_body import Body, HZ, Room, pulses
from robot.sim_robot import K
from spider import model


def simulate(start, seed, directions, targets, params):
    n = len(directions)
    room = Room(start, seed, "clear", "ordinary")
    room.disc[0, 0] = room.initial_disc[0] = 8.
    room.half[0] = 8.5
    body = Body(room, seconds=(n + HZ - 1) // HZ)
    if params is not None:
        delay, speed, tau = params
        body.delay, body.limit, body.lag = delay, speed * body.dt, min(1., body.dt / tau)
    if targets is None:
        for command in directions:
            body.walk(command)
    else:
        for target in targets:
            body.actuate(target)
    path = np.array(body.frames)
    if (len(path) != n + 1 or not np.isfinite(path).all() or body.touch.any() or body.belly.any()
            or np.max(np.abs(path[:, :2])) >= 7. or np.min(path[:, 2]) < .04):
        raise ValueError(f"invalid free walk for {seed}")
    return path[:-1]


def error(read, angles):
    if read.shape != angles.shape:
        raise ValueError("mismatched ticks")
    diff = (pulses(angles) - read) / K
    polled = (np.arange(len(diff))[:, None] + np.arange(18)) % 2 == 0
    return np.degrees(np.sqrt(np.mean(diff[polled] ** 2)))


def replay(root, out):
    params = air.fitted(out)
    rows = []
    for group, walk, start, seed, data in motion_replay.recordings(root / "exp297", root / "exp309"):
        with np.load(root / f"exp371/{walk}.npz") as z:
            reference = dict(z)
        with np.load(root / f"exp372/{walk}.npz") as z:
            np.testing.assert_array_equal(data["track"], z["track"])
            old_path = z["gait"]
        read = reference["read"]
        joint_travel.alternated(read)
        still = np.broadcast_to(np.ravel(model.stand_pose()), read.shape)
        record = dict(group=group, walk=walk, ticks=len(read), still=error(read, still))
        save = {}
        for mode, targets in (("motors", data["demand"]), ("gait", None)):
            for name, response in (("current", None), ("fit", params)):
                path = simulate(start, seed, data["command"], targets, response)
                angles = path[:, 7:25]
                record[f"{name}_{mode}"] = error(read, angles)
                if name == "current":
                    np.testing.assert_allclose(angles, reference[mode], rtol=0., atol=1.e-10)
                else:
                    save[mode] = angles
                if mode == "gait":
                    poses = np.array([(*q[:2], settle_trial.heading(q)) for q in path])
                    if name == "current":
                        np.testing.assert_allclose(poses, old_path, rtol=0., atol=1.e-10)
                    else:
                        save["poses"] = poses
        np.savez_compressed(out / f"{walk}.npz", **save)
        rows.append(record)
        print(walk, len(read), "ticks matched", flush=True)
    if len({r["walk"] for r in rows}) != 26:
        raise ValueError("missing walk")
    write(out / "joints.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.root, args.out)
