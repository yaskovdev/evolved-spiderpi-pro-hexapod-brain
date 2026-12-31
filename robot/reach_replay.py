"""Exp371. Replay both levels of the real gait commands, without an obstacle or a pose correction."""
import argparse
from pathlib import Path

import numpy as np

from robot import joint_travel, motion_replay, paired_report, settle_trial
from robot.mat_replay import write
from robot.return_body import Body, HZ, Room


def verify(body, folder, name, track):
    cut, _ = motion_replay.interval(track, len(body.frames) - 1)
    if cut is None:
        return 0
    a, b = np.rint(cut[[0, -1], 0] * HZ).astype(int)
    poses = np.array([(*q[:2], settle_trial.heading(q)) for q in body.frames[a:b + 1]])
    with np.load(folder) as ref:
        np.testing.assert_allclose(motion_replay.local(poses), ref[name], rtol=0., atol=1e-5)
    return len(poses)


def rollout(start, seed, values, folder, name):
    n = len(values["command"])
    room = Room(start, seed, "clear", "ordinary")
    room.disc[0, 0] = room.initial_disc[0] = 8.
    room.half[0] = 8.5
    body = Body(room, seconds=(n + HZ - 1) // HZ)
    for command, target in zip(values["command"], values["demand"], strict=True):
        if name == "gait":
            body.walk(command)
        else:
            body.actuate(target)
    path = np.array(body.frames)
    if (len(path) != n + 1 or not np.isfinite(path).all() or body.touch.any() or body.belly.any()
            or np.max(np.abs(path[:, :2])) >= 7. or np.min(path[:, 2]) < .04):
        raise ValueError(f"not a free walk on {folder.stem} {name}")
    return path, verify(body, folder, name, values["track"])


def replay(start, seed, values, folder):
    traces, counts = {}, {}
    for name in ("gait", "motors"):
        path, counts[name] = rollout(start, seed, values, folder, name)
        # The reading at tick k precedes the motor targets of k.
        traces[name] = path[:-1, 7:25]
    return traces, counts


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with np.load(root / "exp370/resets.npz") as saved:
        resets = dict(saved)
    for group, walk, start, seed, values in motion_replay.recordings(root / "exp297", root / "exp309"):
        if group == "approach":
            body, _ = paired_report.decisions(root / "exp297" / walk)
            read = np.array([r[1] for r in body["log"]])
        else:
            read = resets.pop(walk)
        if read.shape != values["demand"].shape:
            raise ValueError("misaligned input data")
        joint_travel.alternated(read)
        paths, counts = replay(start, seed, values, root / f"exp309/{walk}.npz")
        np.savez_compressed(out / f"{walk}.npz", read=read, **paths)
        row = dict(group=group, walk=walk, ticks=len(read), blocks=(len(read) - 2) // HZ, **counts)
        rows.append(row)
        print(walk, row["blocks"], "blocks,", *counts.values(), "reference poses", flush=True)
    if resets or len(rows) != 26 or sum(r["gait"] > 0 for r in rows) != 21:
        raise ValueError("incomplete comparison with exp309")
    write(out / "coverage.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
