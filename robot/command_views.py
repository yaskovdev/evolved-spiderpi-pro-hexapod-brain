"""Exp345. Match first demands and score the very next exposure, not the next successful detection."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_trial, staged_trial

N = 10000
PRIMARY = "0.1-inf"
MODELS = ("reset", "view", "scene")


def first_command(make, first, arm):
    from robot import return_walk
    from spider import belief_rest, belief_step

    if arm == "still":
        return np.zeros(3)
    teacher = make(1)
    scan = staged_trial.policy(arm, return_walk.SPEEDS)
    policy = scan or belief_step.Policy(1, arm)
    previous = teacher.previous.copy()
    proposed = teacher(first)
    action, _ = policy.decide(first, teacher, previous, proposed)
    rest = proposed[0, 3] > 0.
    if scan and not rest:
        rest = belief_rest.options(teacher.memory, previous, action, first["alive"], return_walk.SPEEDS)["choice"][0]
    if rest or (action[0, 1] > 0. and first["reading"][0] < .25):
        raise ValueError("unexpected stop at the first decision")
    return action[0]


def supported(command, sent, ticks):
    return bool(len(ticks) and np.all(np.abs(command - sent) < .0006)
                and np.all(np.abs(ticks - command) < .0006))


def recordings(root, make):
    from robot import apartment, blind_goal, echo_poses, guard_report, paired_report, settle_trial, start_views

    clocks = guard_report.read(root / "exp317/clock.tsv")
    refs = {(r["walk"], int(r["index"])): blind_goal.reference(r)
            for r in guard_report.read(root / "exp333/reference.tsv")
            if not float(r["shift"]) and np.isinf(float(r["height"]))}
    for start in leg_trial.starts(root / "exp297"):
        name = start["walk"]
        folder = root / "exp297" / name
        commands = {arm: first_command(make, apartment.first_view(folder), arm) for arm in staged_trial.ARMS}
        body, log = paired_report.decisions(folder)
        frames = list(blind_goal.records(folder))[:2]
        clock = [r for r in clocks if r["walk"] == name][:2]
        if [(int(r["decision"]), int(r["matched"])) for r in clock] != [(1, 1), (2, 1)]:
            raise ValueError("unmatched camera clock")
        receipts = np.array([float(r["receipt"]) for r in clock])
        move = next(r[0] for r in body["log"] if any(r[5]))
        track, disc, scale = paired_report.track(folder)
        tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
        tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
        fixes = [refs[name, i] for i in range(2)]
        shift = None
        if all(f is not None for f in fixes):
            shift = max(100 * np.linalg.norm(f[1] - disc) for f in fixes)
        for lag, height in product(start_views.LAGS, echo_poses.HEIGHTS):
            a, b = receipts - lag
            if not a < move or not a < b:
                raise ValueError("unexpected first exposure")
            ticks = np.array([r[5] for r in body["log"] if move <= r[0] <= b])
            poses = []
            for t in (a, b):
                _, fix = echo_poses.nearest(tr, t, 0.)
                poses.append(None if fix is None else settle_trial.projected(fix, scale, height, .16))
            if poses[0] is not None and paired_report.signed_cm(poses[0], disc) >= 0:
                raise ValueError("standing already reaches the disc")
            reason = ""
            if b <= move:
                reason = "before_motion"
            elif shift is None:
                reason = "no_rim"
            elif shift > 2.:
                reason = "moving_disc"
            elif any(p is None for p in poses):
                reason = "no_pose"
            row = dict(walk=name, setting=f"{lag:g}-{height:g}", interval=b - a, after_move=b - move,
                       ticks=len(ticks), rim_cm=shift, reason=reason)
            for i, frame in enumerate(frames):
                row[f"raw{i}"] = int(frame["found"] is not None)
                row[f"seen{i}"] = int(frame["seen"])
            actions = []
            for arm, cmd in commands.items():
                ok = supported(cmd, log[0]["command"], ticks)
                actions.append(dict(**row, arm=arm, turn=cmd[0], forward=cmd[1], side=cmd[2],
                                    matched=int(ok), referenced=int(ok and not reason)))
            yield row, actions, None if reason else (np.array(poses), disc, frames[0]["found"])


def forecast(row, pair, draws):
    from robot import centre_error, paired_error

    poses, disc, first = pair
    _, _, angle, distance = paired_error.geometry(poses, disc)
    points = np.column_stack((angle, distance))
    inside = paired_error.usable(angle, distance)
    separation = np.linalg.norm((points[1] - points[0]) / centre_error.SCALES)
    history = .9 * (row["raw0"] - .55) if inside[0] else 0.
    probs = np.array([.55, .55 + history * max(0., 1. - separation), .55 + history]) * inside[1]
    info = dict(**row, both=int(inside.all()), gap=separation)
    for j in (0, 1):
        info.update({f"angle{j}": np.degrees(angle[j]), f"range{j}": distance[j], f"inside{j}": int(inside[j])})
    for model in ("raw", *centre_error.MODELS):
        gate = 1.
        if model != "raw":
            noise = draws
            if model != "fresh" and row["seen0"]:
                residual = np.array([(first[0] - angle[0]) / centre_error.ANGLE,
                                     (first[1] / distance[0] - 1.) / centre_error.RANGE])
                share, fresh = centre_error.factor(points, model)[1]
                noise = share * residual + fresh * draws
            a = angle[1] + centre_error.ANGLE * noise[:, 0]
            d = distance[1] * (1. + centre_error.RANGE * noise[:, 1])
            gate = paired_error.usable(a, d).mean()
        yield dict(**info, error=model, observed=row["raw1" if model == "raw" else "seen1"],
                   gate=gate, **dict(zip(MODELS, gate * probs, strict=True)))


def changes(names, delta, unit):
    keys = [w if unit == "walk" else w[1:] for w in names]
    labels, index = np.unique(keys, return_inverse=True)
    n = len(labels)
    weights = np.random.default_rng(345).multinomial(n, np.full(n, 1. / n), size=N)[:, index]
    # Some pairs have only one referenced walk. Keep the mean over walks in each resample.
    sample = (weights @ delta) / weights.sum(axis=1)
    return n, *np.percentile(sample, [2.5, 97.5])


def summarize(scores):
    groups = defaultdict(list)
    for r in scores:
        for scope in ("all", "both") if r["both"] else ("all",):
            groups[r["setting"], r["error"], scope].append(r)
    for (setting, error, scope), rows in groups.items():
        names = [r["walk"] for r in rows]
        brier = {m: np.array([(r[m] - r["observed"])**2 for r in rows]) for m in MODELS}
        for m in MODELS[1:]:
            delta = brier[m] - brier["reset"]
            row = dict(setting=setting, error=error, scope=scope, model=m, n=len(names),
                       seen=sum(r["observed"] for r in rows), reset=brier["reset"].mean(),
                       score=brier[m].mean(), delta=delta.mean())
            for unit in ("walk", "pair"):
                n, low, high = changes(names, delta, unit)
                row.update({unit + "_n": n, unit + "_low": low, unit + "_high": high})
            yield row


def main(root, out):
    make = leg_trial.controller(root / "exp297")
    from robot.mat_replay import write

    draws = np.random.default_rng(345).standard_normal((N, 2))
    inventory, commands, scores = [], [], []
    for row, actions, pair in recordings(root, make):
        inventory.append(row)
        commands.extend(actions)
        if pair is not None:
            scores.extend(forecast(row, pair, draws))
    if len({(r["walk"], r["setting"], r["arm"]) for r in commands}) != 12 * 6 * len(staged_trial.ARMS):
        raise ValueError("incomplete recordings")
    summary = list(summarize(scores))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("inventory", inventory), ("commands", commands), ("scores", scores), ("summary", summary)):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["setting"] == PRIMARY:
            print(r["scope"], r["n"], r["error"], r["model"], *(round(r[k], 4) for k in ("reset", "score", "delta")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
