"""Exp309. Replay the same real motion at the gait, motor and command odometry levels.

    python -m robot.motion_replay runs/exp297 runs/exp309
"""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import leg_trial, motion_inputs, paired_report, settle_trial
from robot.floor_replay import live_brain
from robot.mat_replay import write
from robot.return_body import Body, FIRST, HZ, Room

SHIFTS = (0., -.1, .1)
MODELS = ("still", "gait", "motors", "gyro", "elapsed")


def recordings(directory, out):
    for i, start in enumerate(leg_trial.starts(directory)):
        folder = directory / start["walk"]
        log, decisions = paired_report.decisions(folder)
        tr, _, _ = paired_report.track(folder)
        tr = tr[tr[:, 1] == 1]
        tr[:, 0] -= log["began"]
        tr[:, 0] -= np.median([r["wall"] - r["robot_clock"] for r in decisions])
        yield "approach", folder.name, start, FIRST + i, motion_inputs.inputs(log, tr[:, [0, 2, 3, 4]])
    paths = sorted((out / "inputs").glob("reset*.npz"))
    if len(paths) != 14:
        raise ValueError("expected 14 reset recordings from motion_inputs")
    for i, path in enumerate(paths):
        with np.load(path) as z:
            yield "reset", path.stem, dict(dx=3., dy=0., heading=0.), 309000 + i, dict(z)


def interval(track, ticks):
    if not len(track):
        return None, "no_tag"
    a, b = (int(np.argmin(abs(track[:, 0] - t))) for t in (1., 4.))
    if abs(track[a, 0] - 1.) > .2 or abs(track[b, 0] - 4.) > .2:
        return None, "missing_fix"
    if round(track[b, 0] * HZ) > ticks:
        return None, "after_walk"
    return track[a:b + 1], ""


def local(poses):
    """Increment from this history's own first pose. Headings in degrees, displacements in metres."""
    theta = math.radians(poses[0, 2])
    c, s = math.cos(theta), math.sin(theta)
    xy = (poses[:, :2] - poses[0, :2]) @ np.array([[c, -s], [s, c]])
    return np.column_stack((xy, np.unwrap(poses[:, 2] - poses[0, 2], period=360.)))


def odometry(commands, rates, elapsed):
    pose = live_brain.Pose()
    trace = np.zeros((len(commands) + 1, 3))
    for t, (command, rate) in enumerate(zip(commands, rates, strict=True), 1):
        yaw = pose.heading + math.radians(rate) / HZ
        pose.walked(command, pose.heading, yaw, 1. / HZ, elapsed=elapsed)
        trace[t] = *pose.pos, math.degrees(yaw)
    return trace


def predictions(start, seed, values, count):
    commands, rates = values["command"][:count], values["yaw_rate"][:count]
    gait, motors = (Body(Room(start, seed, "clear", "ordinary")) for _ in range(2))
    for command, pulses in zip(commands, values["demand"][:count], strict=True):
        gait.walk(command)
        motors.actuate(pulses)
    tracks = dict(still=np.zeros((count + 1, 3)))
    for name, body in (("gait", gait), ("motors", motors)):
        tracks[name] = np.array([(*q[:2], settle_trial.heading(q)) for q in body.frames])
    for name in ("gyro", "elapsed"):
        tracks[name] = odometry(commands, rates, name == "elapsed")
    return tracks


def score(group, walk, start, seed, values, track, out):
    times = track[[0, -1], 0]
    n = len(values["command"])
    traces = predictions(start, seed, values, min(n, round((times[1] + max(SHIFTS)) * HZ)))
    phone = local(track[:, 1:])
    for shift in SHIFTS:
        a, b = (round(t * HZ) for t in times + shift)
        if a < 0 or b > n:
            continue
        motion = {k: local(v[a:b + 1]) for k, v in traces.items()}
        if not shift:
            np.savez_compressed(out / f"{walk}.npz", time=track[:, 0] - times[0], phone=phone, **motion)
        for model, path in motion.items():
            real, pred = phone[-1], path[-1]
            yaw_error = math.remainder(pred[2] - real[2], 360.)
            yield dict(group=group, walk=walk, shift=shift, first=times[0], last=times[1], model=model,
                       forward_cm=100 * real[0], left_cm=100 * real[1], turn=real[2],
                       predicted_f_cm=100 * pred[0], predicted_l_cm=100 * pred[1], predicted_turn=pred[2],
                       error_cm=100 * np.linalg.norm(pred[:2] - real[:2]), error_deg=abs(yaw_error),
                       projected_cm=100 * np.linalg.norm(pred[:2] - real[:2] * (1. - .16 / 1.8)))


def summary(rows):
    for group in ("approach", "reset"):
        for shift in SHIFTS:
            for model in MODELS:
                part = [r for r in rows if (r["group"], r["shift"], r["model"]) == (group, shift, model)]
                if part:
                    yield dict(group=group, shift=shift, model=model, n=len(part),
                               **{k: np.median([r[k] for r in part])
                                  for k in ("error_cm", "error_deg", "projected_cm")})


def main(directory, out):
    evidence, results = [], []
    for group, walk, start, seed, values in recordings(directory, out):
        n = len(values["command"])
        track, reason = interval(values["track"], n)
        evidence.append(dict(group=group, walk=walk, ticks=n, fixes=len(values["track"]), excluded=reason))
        if track is not None:
            results.extend(score(group, walk, start, seed, values, track, out))
    write(out / "recordings.tsv", evidence)
    write(out / "motion.tsv", results)
    table = list(summary(results))
    write(out / "summary.tsv", table)
    print("group, model, walks, median cm, degrees, height-adjusted cm")
    for row in table:
        if not row["shift"]:
            print(row["group"], row["model"], row["n"],
                  *(round(row[k], 2) for k in ("error_cm", "error_deg", "projected_cm")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
