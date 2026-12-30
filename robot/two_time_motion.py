"""Exp347. Move virtual landmarks from a real exposure to the decision, scoring only against the phone."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

import numpy as np

from robot import approach_risk, echo_poses, guard_report, motion_inputs, motion_replay
from robot import paired_report, settle_trial, start_views
from robot.mat_replay import write
from spider import forage2d

MODELS = ("still", "client", "turn", "gait")
PRIMARY = "0.1-inf"
ANGLES = np.radians([-30., 0., 30.])
POINTS = np.column_stack((forage2d.CAMERA_X + np.cos(ANGLES), np.sin(ANGLES)))


def transport(points, move):
    """Static points in the old body frame. The displacement is in those axes too, yaw in degrees."""
    return approach_risk.rotate(points - move[:2], -np.radians(move[2]))


def client(previous, current, age):
    if previous is None:
        return None
    span = current["time"] - previous["sent_time"]
    if span <= 0. or not 0. <= age <= span:
        return None
    fraction = age / span
    end = np.array([*current["pos"], np.degrees(current["heading"])])
    turn = math.remainder(current["heading"] - previous["sent_heading"], math.tau)
    delta = np.r_[end[:2] - previous["sent_pos"], np.degrees(turn)]
    return motion_replay.local(np.array([end - fraction * delta, end]))[-1]


def estimates(ticks, poses, previous, current, decision, lag):
    age = current["frame_age"] + lag
    start = decision - age
    a, b = np.searchsorted(ticks, [start, decision], side="right")
    gait = turn = None
    if ticks[0] <= start <= decision <= ticks[-1]:
        # poses[0] is before the first tick. No interpolation towards a later gyro sample.
        gait = motion_replay.local(poses[[a, b]])[-1]
        turn = np.array([0., 0., gait[2]])
    return dict(still=np.zeros(3), client=client(previous, current, age), turn=turn, gait=gait), a, b


def reference(track, scale, height, capture, decision):
    (da, a), (db, b) = (echo_poses.nearest(track, t, 0.) for t in (capture, decision))
    if a is None or b is None or max(abs(da), abs(db)) > .060:
        return None, da, db, "no_fix"
    if capture >= decision or capture + da >= decision + db:
        return None, da, db, "unordered"
    poses = np.array([settle_trial.projected(p, scale, height, .16) for p in (a, b)])
    return motion_replay.local(poses)[-1], da, db, ""


def recordings(root):
    clock = guard_report.read(root / "exp317/clock.tsv")
    stamps = {(r["walk"], int(r["decision"])): r for r in clock}
    if len(stamps) != len(clock):
        raise ValueError("duplicate frame")
    for folder in paired_report.approaches(root / "exp297"):
        body, log = paired_report.decisions(folder)
        data = motion_inputs.inputs(body, None)
        ticks = np.array([r[0] for r in body["log"]])
        if not np.all(np.diff(ticks) > 0.):
            raise ValueError("unordered gait log")
        poses = motion_replay.odometry(data["command"], data["yaw_rate"], elapsed=True)
        track, _, scale = paired_report.track(folder)
        track = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
        track[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
        for i, r in enumerate(log, 1):
            stamp = stamps.pop((folder.name, i))
            now = r["robot_clock"] - body["began"]
            if not r["frame_fresh"] or abs(now - r["frame_age"] - float(stamp["estimate"])) > 1e-6:
                raise ValueError("inconsistent frame clock")
            previous = log[i - 2] if i > 1 else None
            for lag, height in product(start_views.LAGS, echo_poses.HEIGHTS):
                moves, a, b = estimates(ticks, poses, previous, r, now, lag)
                key = dict(walk=folder.name, decision=i, setting=f"{lag:g}-{height:g}")
                receipt = float(stamp["receipt"]) if int(stamp["matched"]) else None
                truth = da = db = None
                reason = "unmatched"
                if receipt is not None:
                    truth, da, db, reason = reference(track, scale, height, receipt - lag, now)
                if not reason:
                    if previous is None:
                        reason = "first"
                    elif moves["client"] is None:
                        reason = "outside_client"
                    elif moves["gait"] is None:
                        reason = "outside_gait"
                row = dict(**key, request=now, receipt=receipt, frame_age=r["frame_age"],
                           send_delay=r["sent_time"] - r["time"], exposure_ticks=a, decision_ticks=b,
                           exposure_dt=da, decision_dt=db, reason=reason)
                yield row, moves, truth
    if stamps:
        raise ValueError("unaccounted camera records")


def scores(row, moves, truth):
    actual = transport(POINTS, truth)
    for name, move in moves.items():
        error = 100 * np.linalg.norm(transport(POINTS, move) - actual, axis=1)
        yield dict(walk=row["walk"], decision=row["decision"], setting=row["setting"], model=name,
                   real_x=truth[0], real_y=truth[1], real_deg=truth[2], x=move[0], y=move[1], deg=move[2],
                   right=error[0], centre=error[1], left=error[2], cm=error.mean(),
                   degrees=abs(math.remainder(move[2] - truth[2], 360.)))


def walks(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["setting"], r["walk"], r["model"]].append(r)
    for (setting, walk, model), part in groups.items():
        result = dict(setting=setting, walk=walk, model=model, n=len(part))
        for k in ("cm", "degrees"):
            result[k], result[k + "90"] = np.percentile([r[k] for r in part], [50, 90])
        yield result


def resample(names, errors, pairs):
    labels, index = np.unique([w[1:] if pairs else w for w in names], return_inverse=True)
    n = len(labels)
    draws = np.random.default_rng(347).integers(n, size=(10000, n))
    # Keep both members of a pair together, even if some other pair has only one usable walk.
    members = np.full((n, 2 if pairs else 1, len(MODELS)), np.nan)
    for j in range(n):
        group = errors[index == j]
        members[j, :len(group)] = group
    return np.nanmedian(members[draws], axis=(1, 2))


def summary(table):
    for setting in dict.fromkeys(r["setting"] for r in table):
        part = {(r["walk"], r["model"]): r for r in table if r["setting"] == setting}
        names = sorted({w for w, _ in part})
        errors = np.array([[part[w, m]["cm"] for m in MODELS] for w in names])
        samples = {u: resample(names, errors, u == "pair") for u in ("walk", "pair")}
        for i, model in enumerate(MODELS):
            result = dict(setting=setting, model=model, walks=len(names), n=sum(part[w, model]["n"] for w in names),
                          wins=(errors[:, i] < errors[:, 0]).sum())
            for k in ("cm", "cm90", "degrees", "degrees90"):
                result[k] = np.median([part[w, model][k] for w in names])
            result["p90_walk"] = np.percentile(errors[:, i], 90)
            for j in (0, -1):
                key = MODELS[j]
                result[key] = result["cm"] - np.median(errors[:, j])
                for unit, medians in samples.items():
                    low, high = np.percentile(medians[:, i] - medians[:, j], [2.5, 97.5])
                    result[f"{key}_{unit}_lo"], result[f"{key}_{unit}_hi"] = low, high
            yield result


def main(root, out):
    inventory, comparisons = [], []
    for row, moves, truth in recordings(root):
        inventory.append(row)
        if not row["reason"]:
            comparisons.extend(scores(row, moves, truth))
    by_walk = list(walks(comparisons))
    results = list(summary(by_walk))
    # Exploratory sensitivity: changing exposure can also change which decisions have two fixes.
    common = set.intersection(*({(r["walk"], r["decision"]) for r in inventory
                                 if not r["reason"] and r["setting"] == f"{lag:g}-{height:g}"}
                                for lag, height in product(start_views.LAGS, echo_poses.HEIGHTS)))
    matched = [r for r in comparisons if (r["walk"], r["decision"]) in common]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("frames", inventory), ("points", comparisons), ("walks", by_walk), ("summary", results),
                       ("common", list(summary(list(walks(matched)))))):
        write(out / f"{name}.tsv", rows)
    for r in results:
        print(r["setting"], r["model"], r["n"], r["wins"], "/", r["walks"],
              *(round(r[k], 3) for k in ("cm", "cm90", "degrees")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
