"""Exp316. Two real camera frames before the first nonzero command. No replay after changing an action.

    python -m robot.start_views runs/exp297 runs/exp316
    python -m robot.start_views runs/exp297 runs/exp316 --measured
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from robot import echo_clock, echo_poses, guard_report, mat_detector, paired_report, settle_trial
from robot.floor_replay import live_brain
from robot.mat_replay import write
from spider import forage2d, landing

LAGS = (.1, 0., .2)
CONTROLS = ("open", "turn-room", "wall-0.5", "wall-0.75", "lit-1")


def next_view(times, i, move=np.inf):
    """Choose by receipt time alone, before testing either frame for the mat."""
    j = int(np.searchsorted(times, times[i] + .20))
    if j < len(times) and times[j] <= min(times[i] + .50, move - 1 / echo_clock.HZ):
        return j
    return None


def detect(frame):
    if frame is None:
        raise ValueError("unreadable image")
    return mat_detector.detect(frame, live_brain.CAMERA_HEIGHT, live_brain.CAMERA_PITCH)


def vector(found):
    if found is None or not forage2d.in_mat_sight(*found[:2]):
        return None
    a, d = found[:2]
    return np.array([forage2d.CAMERA_X + d * math.cos(a), d * math.sin(a)])


def frames(folder, body, first):
    match = (folder / "frames" / first["frame"]).read_bytes()
    files = sorted((folder / "body").glob("eye-*.jpg"))
    i, = [k for k, f in enumerate(files) if f.read_bytes() == match]
    times = np.array([float(f.stem[4:]) - body["began"] for f in files])
    move = next(t[0] for t in body["log"] if any(t[5]))
    if times[i] < .5 or not np.all(np.diff(times) > 0.) or times[i] >= move:
        raise ValueError(f"camera or arm timing on {folder.name}")
    j = next_view(times, i, move)
    for k in (i, j):
        if k is not None:
            found = detect(cv2.imread(str(files[k])))
            yield dict(walk=folder.name, frame=k, time=times[k], move=move,
                       **dict(zip(("angle", "distance", "score"), found or (None,) * 3, strict=True)))


def gyro(log, times, bias):
    ticks = [r[0] for r in log]
    if not np.all(np.diff(ticks) > 0.):
        raise ValueError("unordered gait clock")
    rates = np.array([r[3][5] for r in log]) - bias
    heading = np.r_[0., np.cumsum(rates) / (echo_clock.HZ * echo_clock.SCALE)]
    return heading[np.searchsorted(ticks, times, side="right")]


def disagreement(a, b, turn):
    if a is not None and b is not None:
        return np.linalg.norm(settle_trial.rotate(b, turn) - a)
    return np.inf


def controls():
    for name in CONTROLS:
        path = echo_clock.CAPTURES / "ranges-20261219" / f"{name}.npz"
        with np.load(path) as z:
            info = json.loads(str(z["meta"]))
            times = z["times"] - info["start"]
        views = [vector(detect(frame)) for frame in mat_detector.frames_of(path)]
        if len(views) != len(times) or not np.all(np.diff(times) > 0.):
            raise ValueError(f"camera clock in {name}")
        # The older films have no measured gyro bias. Keep the raw turn and count all double detections too.
        yaw = gyro(info["log"], times - LAGS[0], 0.)
        pairs = [(i, j) for i in range(len(times)) if (j := next_view(times, i)) is not None]
        both = [(i, j) for i, j in pairs if views[i] is not None and views[j] is not None]
        confirmed = sum(disagreement(views[i], views[j], yaw[j] - yaw[i]) <= landing.DISC for i, j in both)
        yield dict(film=name, frames=len(views), seen=sum(v is not None for v in views),
                   pairs=len(pairs), both=len(both), confirmed=confirmed)


def read_view(r):
    if r["angle"] in (None, ""):
        return None
    return tuple(float(r[k]) for k in ("angle", "distance", "score"))


def compare(folder, records):
    body, decisions = paired_report.decisions(folder)
    track, disc, scale = paired_report.track(folder)
    tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
    tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in decisions])
    logged = paired_report.events(folder / "ranges.jsonl")[0]
    a = read_view(records[0])
    if ((list(a) if a else None) != logged["found"] or (vector(a) is not None) != decisions[0]["seen"]
            or logged["frame"] != decisions[0]["frame"]):
        raise ValueError(f"first observation not reproduced on {folder.name}")
    times = np.array([float(r["time"]) for r in records])
    move = next(t[0] for t in body["log"] if any(t[5]))
    if (len(times) not in (1, 2) or times[0] - max(LAGS) < .5 or times[0] >= move
            or (len(times) == 2 and next_view(times, 0, move) != 1)):
        raise ValueError(f"invalid observation times on {folder.name}")
    views = vector(a), vector(read_view(records[1])) if len(records) == 2 else None
    for lag in LAGS:
        yaw = gyro(body["log"], times - lag, body["gyro_bias"][2])
        gap = disagreement(*views, yaw[-1] - yaw[0])
        for height in echo_poses.HEIGHTS:
            row = dict(walk=folder.name, lag=lag, height=height, eligible=int(len(records) == 2),
                       mapped=int(any(r.get("marks") for r in decisions[:2])), turn=yaw[-1] - yaw[0],
                       gap_cm=100 * gap if np.isfinite(gap) else None, pair=int(gap <= landing.DISC))
            for j, v in enumerate(views):
                err = None
                if v is not None:
                    _, fix = echo_poses.nearest(tr, times[j] - lag, 0.)
                    if fix is not None:
                        pose = settle_trial.projected(fix, scale, height, .16)
                        err = pose[:2] + settle_trial.rotate(v, pose[2]) - disc
                row.update({f"seen{j}": int(v is not None),
                            f"x{j}": err[0] if err is not None else None, f"y{j}": err[1] if err is not None else None,
                            f"cm{j}": 100 * np.linalg.norm(err) if err is not None else None})
            yield row


def summary(rows):
    for lag in LAGS:
        for height in echo_poses.HEIGHTS:
            part = [r for r in rows if r["lag"] == lag and r["height"] == height]
            pairs = [r for r in part if r["pair"]]
            timed = [r for r in pairs if r["cm0"] is not None and r["cm1"] is not None]
            yield dict(lag=lag, height=height, n=len(part), eligible=sum(r["eligible"] for r in part),
                       first=sum(r["seen0"] for r in part), second=sum(r["seen1"] for r in part),
                       mapped=sum(r["mapped"] for r in part), pairs=len(pairs), timed=len(timed),
                       inside=sum(r["cm1"] <= 100 * landing.DISC for r in timed),
                       **{k: np.median([r[k] for r in timed]) if timed else None for k in ("cm0", "cm1", "gap_cm")})


def main(directory, out, measured):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    folders = list(paired_report.approaches(directory))
    path = out / "views.tsv"
    if not measured:
        views = []
        for folder in folders:
            body, log = paired_report.decisions(folder)
            views.extend(frames(folder, body, log[0]))
        write(path, views)
    data = guard_report.read(path)
    rows = [r for f in folders for r in compare(f, [v for v in data if v["walk"] == f.name])]
    table = list(summary(rows))
    for name, records in (("errors", rows), ("summary", table), ("controls", list(controls()))):
        write(out / f"{name}.tsv", records)
    sheet = echo_clock.CAPTURES / "slam-20261228/frames3/00126-0126.01.jpg"
    print("sheet (single frame)", detect(cv2.imread(str(sheet))))
    print(*table[0])
    for row in table:
        print(*row.values())
    robust = [f.name for f in folders if all(r["pair"] and r["cm1"] is not None and r["cm1"] <= 100 * landing.DISC
                                            for r in rows if r["walk"] == f.name)]
    print("consistent and accurate in all six", robust)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="use the published frame measurements")
    args = parser.parse_args()
    main(args.directory, args.out, args.measured)
