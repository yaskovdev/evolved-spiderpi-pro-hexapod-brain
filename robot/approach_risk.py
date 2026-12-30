"""Exp298: time stock-sensor warnings on recorded motion. Only the scorer sees the overhead labels."""
import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.special import ndtri
from scipy.stats import qmc

from robot import guard_replay, guard_report, mat_replay
from robot.floor_replay import live_brain
from spider import forage2d, step_guard, world2d

SAMPLES = qmc.Sobol(6, seed=298).random_base2(8)
Z = ndtri(SAMPLES[:, 1:])
HALF = forage2d.FIELD / (forage2d.WALL_RAYS - 1)
ERROR = math.hypot(forage2d.MEASURED_PLACE, forage2d.MEASURED_FRAME)
METHODS = ("sonar", "narrow", "narrow_green", "sweep", "sweep_green")
SHIFTS = (-.5, 0., .5)


class Return(NamedTuple):
    time: float
    keep: float
    source: str
    pos: np.ndarray
    walked: float
    vectors: np.ndarray
    radius: float


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y = xy.T
    return np.column_stack((c * x - s * y, s * x + c * y))


def readings(r, walked, view, *, direct=False):
    """Each cloud represents *one* return, in the axes of the walk but relative to that reading's pose."""
    def cloud(name, keep, origin, angle, distance, age):
        xy = np.column_stack((origin + distance * np.cos(angle), distance * np.sin(angle)))
        return Return(r["time"], keep, name, np.asarray(r["pos"]), walked, rotate(xy, r["heading"]),
                      step_guard.RADIUS + step_guard.FORWARD * age)

    if r["sonar_fresh"] and 0. < r["reading"] < .8:
        angle = (2 * SAMPLES[:, 0] - 1) * world2d.SONAR_RAYS[-1]
        distance = np.maximum(0., r["reading"] + world2d.SONAR_NOISE * Z[:, 0])
        yield cloud("echo", step_guard.KEEP, world2d.SONAR_X, angle, distance, 0.)

    walls = np.asarray(r[view])
    near = walls < .9
    narrow = step_guard.narrow_groups(near[None])[0]
    x = forage2d.CAMERA_X
    for j in np.flatnonzero(near):
        a = forage2d.WALL_ANGLES[j]
        lo, hi = max(-forage2d.FIELD, a - HALF), min(forage2d.FIELD, a + HALF)
        angle = lo + (hi - lo) * SAMPLES[:, 0]
        # A depth estimate on the object is not a censored view of where the floor ends.
        if not direct and walls[j] <= forage2d.WALL_NEAR[j] + .0005:
            rim = np.sqrt(world2d.RADIUS**2 - (x * np.sin(angle))**2) - x * np.cos(angle)
            distance = rim + (forage2d.WALL_NEAR[j] - rim) * SAMPLES[:, 1]
            source, keep = f"bound{j}", step_guard.KEEP
        else:
            bias = 0. if direct else forage2d.MEASURED_BIAS
            distance = walls[j] / (1. + bias + ERROR * Z[:, 0])
            source, keep = f"ray{j}", step_guard.LONG_KEEP if narrow[j] else step_guard.KEEP
        yield cloud(source, keep, x, angle, distance, r["frame_age"])


def relative(hit, r, walked):
    """Only motion since the reading is uncertain. A loop has zero net displacement but nonzero travel."""
    metres = max(0., walked - hit.walked)
    shift = (r["pos"] - hit.pos) * (1. + live_brain.SLAM_SCALE_SD * Z[:, 4:5])
    shift += math.sqrt(live_brain.SLAM_Q_WALK * metres) * Z[:, 1:3]
    yaw = r["heading"] + math.radians(live_brain.SLAM_Q_TURN) * math.sqrt(metres) * Z[:, 3]
    return np.column_stack((rotate(hit.vectors - shift, -yaw), np.full(len(Z), hit.radius)))


@njit(cache=True)
def conflicts(points, previous, command, quarters=4):
    count = 0
    for i in range(len(points)):
        gap = step_guard.clearance(points[i:i+1], previous, command[0], command[1], command[2], quarters)
        if gap == -np.inf:
            count += 1
    return count


def sweep(history, r, walked, previous, command, *, scores=None, quarters=4):
    best, source, when = 0, "", None
    if command[1] or command[2]:
        for hit in history:
            count = conflicts(relative(hit, r, walked), previous, command, quarters)
            if scores is not None:
                scores[hit.time, hit.source] = count
            if count > best:
                best, source, when = count, hit.source, hit.time
    return best, source, when


def replay(name, log, proposals=False):
    commands = [r["proposal"] if proposals else r["command"] for r in log]
    checks = {}
    for key, view in (("narrow", "walls"), ("narrow_green", "filled")):
        rows = [dict(r, walls=r[view]) if r["frame_fresh"] else r for r in log]
        checks[key] = iter(guard_replay.replay(name, rows, ("narrow",), proposals=commands))

    histories = {"walls": [], "filled": []}
    walked, last = 0., None
    for i, r in enumerate(log):
        if not r["frame_fresh"] or r["lie"]:
            last = None
            histories = {"walls": [], "filled": []}
            continue
        previous = np.asarray(log[i - 1]["command"], float) if i else np.zeros(3)
        command = np.asarray(commands[i], float)
        if last is not None:
            walked += math.dist(last, r["pos"])
        last = r["pos"]
        t = r["time"]
        row = dict(walk=name, action="proposal" if proposals else "sent", time=t, frame=r["frame"],
                   forward=command[1], left=command[2], echo=r["reading"],
                   sonar=int(command[1] > 0. and 0. < r["reading"] < .6))
        for key, steps in checks.items():
            step = next(steps)
            if step["frame"] != r["frame"]:
                raise ValueError(f"unpaired check in {name} at {t}")
            row[key] = step["narrow_changed"]
            if proposals and key == "narrow" and row[key] != r["changed"]:
                raise ValueError(f"unreproduced narrow intervention in {name} at {t}")
        for view, key in (("walls", "sweep"), ("filled", "sweep_green")):
            history = [h for h in histories[view] if t - h.time <= h.keep]
            history.extend(readings(r, walked, view))
            histories[view] = history
            count, source, when = sweep(history, r, walked, previous, command)
            row[key] = int(5 * count >= len(SAMPLES))
            row[key + "_count"] = count
            row[key + "_source"] = source
            row[key + "_when"] = when
        if not command[1:].any() and any(row[k] for k in METHODS):
            raise ValueError(f"stationary warning in {name} at {t}")
        yield row


def windows(name, rows, event, methods=METHODS):
    moving = [r for r in rows if r["forward"] or r["left"]]
    for shift in SHIFTS if event else (0.,):
        gap = float(event["gap_video"]) - float(event["lag"]) + shift if event else None
        end = float(event["end_video"]) - float(event["lag"]) + shift if event else None
        eligible = moving if not event else [r for r in moving if .5 <= gap - r["time"] <= 3.]
        for method in methods:
            warnings = [r["time"] for r in moving if r[method]]
            timely = [r["time"] for r in eligible if r[method]]
            late = [] if not event else [t for t in warnings if gap - .5 < t <= end]
            peak = None
            if method + "_count" in rows[0]:
                peak = max((r[method + "_count"] for r in eligible), default=None)
            yield dict(walk=name, action=rows[0]["action"], method=method, shift=shift,
                       evidence=event["evidence"] if event else "uncertain" if name == "b4" else "no contact seen",
                       gap=gap, end=end, flag=int(bool(timely)), first=min(timely, default=None),
                       lead=gap - min(timely) if event and timely else None, late=min(late, default=None),
                       eligible=len(eligible), peak=peak, warnings=len(warnings), moving=len(moving))


def main(directory):
    labels = {"w" + e["walk"]: e for e in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    inputs = json.loads((directory / "inputs.json").read_text())
    if set(inputs) != set(labels) | {f"{arm}{i}" for arm in "ab" for i in range(1, 7)} or len(labels) != 7:
        raise ValueError("expected seven labelled windows and six pairs")
    steps, results = [], []
    for name, log in inputs.items():
        for proposals in (False, True) if name.startswith("b") else (False,):
            rows = list(replay(name, log, proposals))
            steps.extend(rows)
            results.extend(windows(name, rows, labels.get(name)))
    mat_replay.write(directory / "steps.tsv", steps)
    mat_replay.write(directory / "windows.tsv", results)
    for method in METHODS:
        flags = [r for r in results if r["method"] == method and r["flag"]]
        print(method)
        for shift in SHIFTS:
            print(f"  {shift:+.1f} s", *(r["walk"] + ":" + r["evidence"] for r in flags
                                      if r["walk"] in labels and r["shift"] == shift))
        for action in ("sent", "proposal"):
            print(" ", action, *(r["walk"] for r in flags if r["walk"] not in labels and r["action"] == action))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
