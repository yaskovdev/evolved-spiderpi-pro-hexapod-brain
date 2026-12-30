"""Exp312. Predict real echoes at independently measured poses, without rolling out a controller.

    python -m robot.echo_poses runs/exp297 runs/exp312
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from robot import echo_clock, gap_replay, leg_trial, motion_replay, paired_report, settle_trial
from robot.echo_room import Box, Scene, TOL
from robot.mat_replay import write
from robot.return_body import ray_echo

HEIGHTS = (np.inf, 1.8)
SOURCES = ("upright", "disc", "outside", "any")


def walls():
    for distance in (.5, .75, 1., 1.5, 2.7):
        name = f"wall-{distance:g}"
        with np.load(echo_clock.CAPTURES / f"ranges-20261219/{name}.npz") as z:
            log = json.loads(str(z["meta"]))["log"]
        samples = np.array([r[4] for r in log[::echo_clock.EVERY]], float)
        spec = mujoco.MjSpec()
        Box(np.array([-2., distance]), np.array([2., distance]), .1).add(spec.worldbody, "wall")
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        cast = ray_echo(m, d, np.array([0., 0., .16]), (0., 1., 0.))
        median = np.median(samples)
        yield dict(wall=name, n=len(samples), missing=np.isnan(samples).sum(), median=median, cast=cast,
                   match=int(abs(median - cast) <= .05))


def nearest(track, time, shift):
    # Exp309 compares model(t + shift) with film(t).
    target = time - shift
    if not len(track):
        return None, None
    row = track[np.argmin(abs(track[:, 0] - target))]
    dt = row[0] - target
    return dt, row[1:] if abs(dt) <= .20 else None


def replay(folder, start):
    body, decisions = paired_report.decisions(folder)
    track, disc, scale = paired_report.track(folder)
    track = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
    track[:, 0] -= body["began"]
    track[:, 0] -= np.median([r["wall"] - r["robot_clock"] for r in decisions])
    initial = np.r_[disc - [float(start["dx"]), float(start["dy"])], float(start["heading"])]
    scene = Scene(scale, disc)
    frozen = {h: scene.echo(settle_trial.projected(initial, scale, h, .16)) for h in HEIGHTS}
    warned = False
    for sample in gap_replay.replay(body["log"], body["gyro_bias"][2]):
        echo = sample["echo"]
        first = bool(sample["wide"]) and not warned
        warned |= first
        for shift in motion_replay.SHIFTS:
            dt, fix = nearest(track, sample["time"], shift)
            for height in HEIGHTS:
                row = dict(walk=folder.name, tick=sample["tick"], time=sample["time"], echo=echo, first=int(first),
                           shift=shift, height=height, scale=scale, disc_x=disc[0], disc_y=disc[1],
                           dt=dt, timed=int(fix is not None), freeze=frozen[height], x=None, y=None, heading=None,
                           cast=None, box=None, leg=None, disc=None, outside=None, error=None)
                if fix is not None:
                    pose = settle_trial.projected(fix, scale, height, .16)
                    row.update(x=pose[0], y=pose[1], heading=pose[2], cast=scene.echo(pose))
                    if 0. < echo < .60:
                        row.update(scene.gaps(pose, echo))
                yield row


def sources(row):
    upright = min(row["box"], row["leg"]) <= TOL
    disc, outside = row["disc"] <= TOL, row["outside"] <= TOL
    return dict(upright=upright, disc=disc, outside=outside, any=upright or disc or outside)


def across(rows):
    groups = {}
    for row in rows:
        if 0. < row["echo"] < .6:
            groups.setdefault((row["walk"], row["tick"]), []).append(row)
    expected = {(s, h) for s in motion_replay.SHIFTS for h in HEIGHTS}
    for (walk, tick), part in groups.items():
        if len(part) != len(expected) or {(r["shift"], r["height"]) for r in part} != expected:
            raise ValueError("unpaired alignment")
        valid = [r for r in part if r["timed"]]
        row = part[0]
        counts = {k: sum(int(sources(r)[k]) for r in valid) for k in SOURCES}
        yield dict(walk=walk, tick=tick, time=row["time"], echo=row["echo"], first=row["first"],
                   timed=len(valid), **counts, unexplained=int(len(valid) == len(expected) and not counts["any"]))


def summary(rows):
    for first in (True, False):
        cases = [r for r in rows if (r["first"] if first else 0. < r["echo"] < .6)]
        for height in HEIGHTS:
            for shift in motion_replay.SHIFTS:
                arm = [r for r in cases if r["shift"] == shift and r["height"] == height]
                valid = [r for r in arm if r["timed"]]
                match = [r["walk"] for r in valid if abs(r["cast"] - r["echo"]) <= TOL]
                yield dict(group="first" if first else "short", height=height, shift=shift, n=len(arm),
                           timed=len(valid), cast=len(match), a1=match.count("a1"), a2=match.count("a2"),
                           freeze=sum(abs(r["freeze"] - r["echo"]) <= TOL for r in valid),
                           **{k: sum(int(sources(r)[k]) for r in valid) for k in SOURCES})


def main(directory, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for start in leg_trial.starts(directory) for r in replay(directory / start["walk"], start)]
    table = list(summary(rows))
    for name, data in (("poses", rows), ("walls", list(walls())), ("sources", list(across(rows))), ("summary", table)):
        write(out / f"{name}.tsv", data)
    print(*table[0])
    for row in table:
        print(*row.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
