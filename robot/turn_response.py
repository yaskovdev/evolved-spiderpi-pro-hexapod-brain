"""Exp365. Fit only the command to the simulated gait, using the eight Scale turns."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import echo_clock, guard_report, return_body, settle_trial, turn_bearings, turn_inputs
from robot.mat_replay import write

GAINS = tuple(i / 40 for i in range(32, 41))
DELAYS = range(6)
FLOOR = dict(dx=3., dy=0., heading=0.)


def transform(command, gain, delay):
    adjusted = np.array(command, dtype=float, copy=True)
    adjusted[:delay, 0] = 0.
    adjusted[delay:, 0] = gain * command[:max(0, len(adjusted) - delay), 0]
    return adjusted


def walk(start, seed, command, *, refresh=True):
    body = return_body.Body(return_body.Room(start, seed, "clear", "ordinary"), 5)
    spin = []
    for k, demand in enumerate(command):
        if refresh and not k % echo_clock.EVERY:
            body.echo()
        spin.append(body.walk(demand))
    poses = np.array([(*q[:2], settle_trial.heading(q)) for q in body.frames])
    return poses, np.r_[0., np.degrees(np.cumsum(spin))]


def angles(poses, ticks):
    return np.unwrap(poses[:, 2], period=360.)[ticks] - poses[0, 2]


def steady(turn, ticks):
    command = np.zeros((ticks[-1], 3))
    command[:, 0] = turn
    return command


def select(rows):
    grid = {}
    for row in rows:
        key = float(row["gain"]), int(row["delay"])
        loss = np.array([float(row[k]) for k in turn_inputs.PARTS])
        if key in grid or not np.isfinite(loss).all() or float(row["mae"]) != loss.mean():
            raise ValueError("invalid Scale scores")
        grid[key] = loss.mean()
    if grid.keys() != set(product(GAINS, DELAYS)):
        raise ValueError("incomplete calibration grid")

    def best(gains, delays):
        return min(product(gains, delays), key=lambda p: (grid[p], p[1], abs(1. - p[0])))

    return dict(body=(1., 0), gain=best(GAINS, [0]), delay=best([1.], DELAYS), both=best(GAINS, DELAYS))


def freeze(scale, out):
    bank = list(turn_inputs.scale(scale))
    grid = []
    for gain, delay in product(GAINS, DELAYS):
        losses = {}
        for i, (name, turn, ticks, refs) in enumerate(bank):
            command = transform(steady(turn, ticks), gain, delay)
            poses, _ = walk(FLOOR, turn_bearings.FIRST + i, command)
            losses[name] = np.abs(angles(poses, ticks) - refs["gyro"]).mean()
        grid.append(dict(gain=gain, delay=delay, mae=np.mean(list(losses.values())), **losses))
        if delay == max(DELAYS):
            print("completed gain", gain, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "grid.tsv", grid)
    models = select(guard_report.read(out / "grid.tsv"))
    write(out / "fixed.tsv", [dict(model=k, gain=g, delay=d) for k, (g, d) in models.items()])
    print(models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", type=Path, help="exp363/scale.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    freeze(args.scale, args.out)
