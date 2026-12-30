"""Exp344. Forecast the first raw transition after a recorded detection or miss."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import echo_poses, guard_report, mat_echo, paired_error, paired_report, repeat_views, settle_trial, start_views
from robot.mat_replay import write
from spider import world2d

MODELS = ("reset", "view", "scene")


def transition(kind, setting, name, unit, frames, poses, disc):
    observed = [int(start_views.read_view(r) is not None) for r in frames]
    row = dict(kind=kind, setting=setting, name=name, unit=unit, first=observed[0], second=None,
               eligible=0, reason="", gap=None, reset=None, view=None, scene=None)
    if len(frames) < 2:
        return dict(row, reason="no_frame")
    row["second"] = observed[1]
    if kind == "control":
        return dict(row, reason="no_disc")
    if any(p is None for p in poses):
        return dict(row, reason="no_pose")
    _, _, bearing, distance = paired_error.geometry(np.array(poses), disc)
    if not paired_error.usable(bearing, distance).all():
        return dict(row, reason="out_of_field")
    gap = np.hypot((bearing[1] - bearing[0]) / np.radians(28.), (distance[1] - distance[0]) / .30)
    return dict(row, eligible=1, gap=gap, reset=.55, scene=.55 + .9 * (observed[0] - .55),
                view=.55 + .9 * max(0., 1. - gap) * (observed[0] - .55))


def steps(root):
    readings = guard_report.read(root / "exp316/views.tsv")
    for folder in paired_report.approaches(root / "exp297"):
        frames = [r for r in readings if r["walk"] == folder.name]
        body, log = paired_report.decisions(folder)
        track, disc, scale = paired_report.track(folder)
        tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
        tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
        checks = start_views.compare(folder, frames)
        for (lag, height), check in zip(product(start_views.LAGS, echo_poses.HEIGHTS), checks, strict=True):
            poses = []
            for frame in frames:
                _, fix = echo_poses.nearest(tr, float(frame["time"]) - lag, 0.)
                poses.append(None if fix is None else settle_trial.projected(fix, scale, height, .16))
            row = transition("step", f"{lag:g}-{height:g}", folder.name, folder.name, frames, poses, disc)
            if check["eligible"] != (row["second"] is not None) or check["seen0"] != row["first"]:
                raise ValueError("changed exp316 frame or ambiguous initial raw detection")
            yield row


def holds(root):
    groups = defaultdict(list)
    for r in guard_report.read(root / "exp327/readings.tsv"):
        groups[float(r["pitch"]), float(r["phase"]), r["film"]].append(r)
    for (pitch, phase, name), frames in groups.items():
        info = repeat_views.sequence(frames)
        setting = f"{pitch:g}-{phase:g}"
        if info["exposure"] == "control":
            yield transition("control", setting, name, name, frames[:2], None, None)
        elif info["visible"]:
            x, y = mat_echo.placement(name)
            poses = [[0., 0., float(r["yaw"])] for r in frames[:2]]
            yield transition("hold", setting, name, info["place"], frames[:2], poses,
                             np.array([x + world2d.SONAR_X, y]))


def scores(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"], r["setting"]].append(r)
    for (kind, setting), group in groups.items():
        if len(group) != dict(step=12, hold=16, control=5)[kind]:
            raise ValueError("incomplete set")
        valid = [r for r in group if r["eligible"]]
        units = sorted({r["unit"] for r in valid})
        counts = dict(kind=kind, setting=setting, n=len(group), eligible=len(valid), units=len(units),
                      missing=sum(r["reason"] == "no_frame" for r in group),
                      outside=sum(r["reason"] == "out_of_field" for r in group),
                      first=sum(r["first"] for r in group), second=sum(r["second"] or 0 for r in group))
        for start in (0, 1):
            part = [r for r in valid if r["first"] == start]
            counts.update({f"after{start}": len(part), f"seen{start}": sum(r["second"] for r in part),
                           f"units{start}": len({r["unit"] for r in part})})
        for m in MODELS:
            values = [np.mean([(r["second"] - r[m])**2 for r in valid if r["unit"] == unit]) for unit in units]
            counts[m] = np.mean(values) if units else None
        yield counts


def main(root, out):
    rows = [*steps(root), *holds(root)]
    summary = list(scores(rows))
    if len(summary) != 18:
        raise ValueError("incomplete clocks or controls")
    out.mkdir(parents=True, exist_ok=True)
    write(out / "transitions.tsv", rows)
    write(out / "probabilities.tsv", summary)
    for r in summary:
        print(*(r[k] for k in ("kind", "setting", "eligible", "after0", "seen0", "after1", "seen1", *MODELS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
