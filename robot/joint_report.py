"""Exp370. Score fixed odometers on other walks and on the previously selected blind intervals."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import blind_goal, blind_reference, guard_report, joint_travel as travel, motion_replay, paired_report
from robot.mat_replay import write
from robot.return_body import HZ
from spider import forage2d, landing, mat_slam


def audit(path, series, weights):
    inputs = travel.arrays(series)
    if path["still"].any():
        raise ValueError("moving standing control")
    n = len(inputs[0])
    for tick in (n // 3, n // 2, n - 1):
        prefix = travel.predict(*(v[:tick] for v in inputs), weights)
        for name in travel.METHODS:
            np.testing.assert_allclose(prefix[name], path[name][:tick + 1], atol=1e-13, rtol=0.)


def windows(walk, track, paths):
    n = len(paths["still"]) - 1
    long, _ = motion_replay.interval(track, n)
    samples = {}
    for shift in motion_replay.SHIFTS:
        cuts = list(travel.intervals(track, n, shift))
        if long is not None:
            a, b = np.rint((long[[0, -1], 0] + shift) * HZ).astype(int)
            if 0 <= a < b <= n:
                cuts.append((-1, a, b, long[[0, -1]]))
        samples[shift] = cuts
    common = set.intersection(*({t for t, *_ in items} for items in samples.values()))
    for shift, cuts in samples.items():
        for start, a, b, fixes in cuts:
            actual = motion_replay.local(fixes[:, 1:])[-1, :2]
            for name, path in paths.items():
                xy = motion_replay.local(path[[a, b]])[-1, :2]
                for height in blind_reference.HEIGHTS:
                    target = actual * (1. - .16 / height)
                    yield dict(walk=walk, duration=3 if start == -1 else 1, start=1 if start == -1 else start,
                               first=fixes[0, 0], last=fixes[1, 0], a=a, b=b, shift=shift, height=height,
                               common=int(start in common), method=name, x=xy[0], y=xy[1],
                               target_x=target[0], target_y=target[1], cm=100 * np.linalg.norm(xy - target))


def reference(rows, root):
    old = {(r["walk"], r["model"]): r for r in guard_report.read(root / "exp309/motion.tsv")
           if r["group"] == "approach" and float(r["shift"]) == 0. and r["model"] in ("gyro", "elapsed")}
    if len(old) != 22:
        raise ValueError("missing three-second references")
    for r in rows:
        if (r["duration"] == 3 and not r["shift"] and math.isinf(r["height"])
                and r["method"] in ("gyro", "elapsed")):
            ref = old.pop((r["walk"], r["method"]))
            np.testing.assert_allclose([r["first"], r["last"]], [float(ref[k]) for k in ("first", "last")],
                                       rtol=0., atol=1e-10)
            np.testing.assert_allclose([100 * r["x"], 100 * r["y"], r["cm"]],
                                       [float(ref[k]) for k in ("predicted_f_cm", "predicted_l_cm", "error_cm")],
                                       atol=.001, rtol=0.)
    if old:
        raise ValueError("did not reproduce all reference walks")


def at_decisions(body, decisions):
    stamps = np.array([r[0] for r in body["log"]])
    if not np.all(np.diff(stamps) > 0.):
        raise ValueError("non-monotone gait log")
    return np.searchsorted(stamps, [r["robot_clock"] - body["began"] for r in decisions], side="right")


def xy(row, name):
    return np.array([float(row[name + "_" + key]) for key in ("x", "y")]) / 100


def pose(path, i):
    return np.r_[path[i, :2], math.radians(path[i, 2])]


def blind(folder, body, log, paths, selected):
    readings = paired_report.events(folder / "ranges.jsonl")
    ticks = at_decisions(body, log)
    rows = [r for r in selected if r["walk"] == folder.name]
    if not rows:
        return
    if len(rows) != 2 or {float(r["height"]) for r in rows} != set(blind_reference.HEIGHTS):
        raise ValueError("missing projection")
    i, j = int(rows[0]["index"]), int(rows[0]["anchor"])
    if i <= j or not log[j]["seen"] or any(r["seen"] for r in log[j + 1:i + 1]):
        raise ValueError("not the last observation")
    if readings[j]["frame"] != log[j]["frame"]:
        raise ValueError("unmatched sighting")
    bearing, distance, _ = readings[j]["found"]
    zero = np.zeros(1)
    last, _ = mat_slam.reading(forage2d.CAMERA_X, zero, zero, np.array([bearing]), np.array([distance]))
    a, b = ticks[[j, i]]
    predictions = {k: blind_goal.carry(last[0], pose(v, a), pose(v, b)) for k, v in paths.items()}
    for ref in rows:
        if (int(ref["index"]), int(ref["anchor"]), float(ref["time"])) != (i, j, log[i]["time"]):
            raise ValueError("different selected decision")
        np.testing.assert_allclose(predictions["still"], xy(ref, "still"), rtol=0., atol=1e-12)
        target = xy(ref, "actual")
        overlap = landing.overlap(target)
        np.testing.assert_allclose(100 * overlap, float(ref["overlap_cm"]), rtol=0., atol=1e-10)
        estimates = dict(predictions, last=xy(ref, "last"), client=xy(ref, "elapsed"))
        for name, vector in estimates.items():
            gap = landing.overlap(vector)
            error = 100 * np.linalg.norm(vector - target)
            if name in ("last", "client"):
                field = "last_cm" if name == "last" else "elapsed_cm"
                np.testing.assert_allclose(error, float(ref[field]), atol=1e-10, rtol=0.)
            yield dict(walk=folder.name, height=float(ref["height"]), index=i, anchor=j, age=float(ref["age"]),
                       a=a, b=b, method=name, x=vector[0], y=vector[1], actual_x=target[0], actual_y=target[1],
                       cm=error, overlap_cm=100 * gap, actual_cm=100 * overlap, call=int(gap >= 0.),
                       tp=int(gap >= 0. and overlap >= 0.), fp=int(gap >= 0. and overlap < 0.))


def aggregate(rows, methods=travel.METHODS):
    for duration in (1, 3):
        for shift in motion_replay.SHIFTS:
            for height in blind_reference.HEIGHTS:
                for common in (False, True):
                    part = [r for r in rows if (r["duration"], r["shift"], r["height"]) == (duration, shift, height)
                            and (not common or r["common"])]
                    for walk in sorted({r["walk"] for r in part}):
                        group = [r for r in part if r["walk"] == walk]
                        errors = {}
                        for name in methods:
                            values = [r["cm"] for r in group if r["method"] == name]
                            if len(values) * len(methods) != len(group):
                                raise ValueError("unbalanced motion comparison")
                            errors[name] = np.sqrt(np.mean(np.square(values)))
                        yield dict(duration=duration, shift=shift, height=height, common=int(common), walk=walk,
                                   n=len(group) // len(methods), **errors)


def summary(walks):
    settings = ("duration", "shift", "height", "common")
    groups = {}
    for r in walks:
        groups.setdefault(tuple(r[k] for k in settings), []).append(r)
    for key, group in groups.items():
        yield dict(zip(settings, key), walks=len(group), n=sum(r["n"] for r in group),
                   better=sum(r["read"] < r["fit"] for r in group),
                   **{name: np.mean([r[name] for r in group]) for name in travel.METHODS})


def goals(rows):
    for height in blind_reference.HEIGHTS:
        group = [r for r in rows if r["height"] == height]
        last = {r["walk"]: r["cm"] for r in group if r["method"] == "last"}
        for name in (*travel.METHODS, "last", "client"):
            part = [r for r in group if r["method"] == name]
            if len(part) != 8 or len({r["walk"] for r in part}) != 8:
                raise ValueError("different selection from exp333")
            yield dict(height=height, method=name, n=len(part), median_cm=np.median([r["cm"] for r in part]),
                       better=sum(r["cm"] < last[r["walk"]] for r in part),
                       true=sum(r["actual_cm"] >= 0. for r in part), tp=sum(r["tp"] for r in part),
                       fp=sum(r["fp"] for r in part))


def main(root, out):
    with np.load(out / "weights.npz") as saved:
        weights = dict(saved)
    selected = [r for r in guard_report.read(root / "exp333/selected.tsv")
                if not float(r["shift"]) and r["clock"] == "middle"]
    records, motions, targets = [], [], []
    for group, walk, _, _, values in motion_replay.recordings(root / "exp297", root / "exp309"):
        if group != "approach":
            continue
        folder = root / "exp297" / walk
        body, log = paired_report.decisions(folder)
        values["read"] = np.array([r[1] for r in body["log"]])
        paths = travel.predict(*travel.arrays(values), weights)
        audit(paths, values, weights)
        track = values["track"]
        cases = list(windows(walk, track, paths))
        motions.extend(cases)
        targets.extend(blind(folder, body, log, paths, selected))
        records.append(dict(walk=walk, ticks=len(body["log"]), fixes=len(track), decisions=len(log),
                            blind=int(any(r["walk"] == walk for r in selected)),
                            one_s=sum(r["duration"] == 1 and r["method"] == "read" and not r["shift"]
                                      and math.isinf(r["height"]) for r in cases)))
        np.savez_compressed(out / f"{walk}.npz", track=track, **paths)
    reference(motions, root)
    walks = list(aggregate(motions))
    totals, goal = list(summary(walks)), list(goals(targets))
    for name, table in (("approaches", records), ("intervals", motions), ("walks", walks),
                        ("summary", totals), ("blind", targets), ("goals", goal)):
        write(out / f"{name}.tsv", table)
    for r in (*totals, *goal):
        if not r.get("common"):
            print(*(round(x, 4) if isinstance(x, float) else x for x in r.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder with exp297, exp309 and exp333")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
