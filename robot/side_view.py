"""Exp385. Compare real and replayed side steps in the starting axes, on the sonar clock."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import echo_clock, floor_post, motion_replay
from robot.mat_replay import write
from robot.return_body import HZ
from spider import world2d

RANGE = .40
HALF = RANGE * np.sin(world2d.SONAR_RAYS[-1])
ERRORS = ("lateral_mm", "heading_deg", "origin_mm", "point_mm")


def windows(track, commands):
    # The archived pose k precedes command k. The end of a second must have a pose too.
    blocks = (len(commands) - 1) // HZ
    side = commands[:blocks * HZ, 2].reshape(blocks, HZ).mean(axis=1)
    for seconds in (1, 2):
        for b, gap, paths in floor_post.windows(track, blocks + 1 - seconds, first=0, seconds=seconds):
            if seconds == 2 and side[b] * side[b + 1] >= -.12:
                continue
            kind = "switch" if seconds == 2 else "side" if abs(side[b]) >= .35 else "other"
            yield b, kind, gap, side[b:b + seconds], paths


def paths_for(gait, elapsed, start, length):
    sl = slice(start, start + length)
    model, estimate = (floor_post.relative(path[sl]) for path in (gait, elapsed))
    turn = np.zeros_like(model)
    turn[:, 2] = estimate[:, 2]
    return dict(still=np.zeros_like(model), gait=model, turn=turn, elapsed=estimate,
                gait_xy=np.column_stack((model[:, :2], turn[:, 2])))


def project(path, distance=RANGE):
    h = path[:, 2]
    return path[:, :2] + (world2d.SONAR_X + distance) * np.column_stack((np.cos(h), np.sin(h)))


def samples(root):
    for group, walk, _, _, data in motion_replay.recordings(root / "exp297", root / "exp309"):
        elapsed = motion_replay.odometry(data["command"], data["yaw_rate"], True)
        with np.load(root / f"exp372/{walk}.npz") as saved:
            np.testing.assert_array_equal(data["track"], saved["track"])
            gait = saved["gait"]
        if group == "approach":
            with np.load(root / f"exp370/{walk}.npz") as ref:
                np.testing.assert_array_equal(data["track"], ref["track"])
                np.testing.assert_allclose(elapsed, ref["elapsed"], atol=1e-10, rtol=0.)
        if gait.shape != (len(data["command"]), 3) or not np.isfinite(gait).all():
            raise ValueError(f"bad gait replay for {walk}")
        for b, kind, gap, side, phone in windows(data["track"], data["command"]):
            paths = paths_for(gait, elapsed, b * HZ, phone.shape[1])
            yield dict(group=group, walk=walk, start=b, kind=kind, gap=gap), side, phone, paths


def compare(key, side, phone, paths):
    for shift, reference in zip(floor_post.SHIFTS, phone, strict=True):
        for scale in floor_post.SCALES:
            truth = reference[echo_clock.EVERY::echo_clock.EVERY] * (scale, scale, 1.)
            origin, point = project(truth, 0.), project(truth)
            for method, path in paths.items():
                p = path[echo_clock.EVERY::echo_clock.EVERY]
                dh = p[:, 2] - truth[:, 2]
                degrees = np.degrees(np.arctan2(np.sin(dh), np.cos(dh)))
                at_origin = 1000 * np.linalg.norm(project(p, 0.) - origin, axis=1)
                at_point = 1000 * np.linalg.norm(project(p) - point, axis=1)
                for i, row in enumerate(p):
                    tick = (i + 1) * echo_clock.EVERY
                    sign = np.sign(side[0])
                    yield dict(**key, shift=shift, scale=scale, method=method, tick=tick, final=i + 1 == len(p),
                               demand=side[(tick - 1) // HZ], lateral_mm=1000 * (row[1] - truth[i, 1]),
                               heading_deg=degrees[i], origin_mm=at_origin[i], point_mm=at_point[i],
                               along_mm=sign * row[1] * 1000, reference_mm=sign * truth[i, 1] * 1000)


def summarize(rows):
    by_walk, groups = defaultdict(list), defaultdict(list)
    keys = ("group", "kind", "shift", "scale", "method")
    for r in rows:
        for sample in ("all", "dense") if r["gap"] <= .1671 else ("all",):
            by_walk[sample, tuple(r[k] for k in keys), r["walk"]].append(r)
    walks = []
    for (sample, values, walk), polls in by_walk.items():
        end = [r for r in polls if r["final"]]
        row = dict(zip(keys, values, strict=True), sample=sample)
        rms = {k: np.sqrt(np.mean(np.square([r[k] for r in polls]))) for k in ERRORS}
        result = dict(**row, walk=walk, windows=len(end), polls=len(polls), **rms,
                      far_side=sum(abs(r["lateral_mm"]) > 20 for r in end),
                      far_point=sum(r["point_mm"] > 1000 * HALF for r in polls),
                      along_mm=np.mean([r["along_mm"] for r in end]),
                      reference_mm=np.mean([r["reference_mm"] for r in end]))
        walks.append(result)
        groups[sample, values].append(result)
    totals = []
    for (sample, values), items in groups.items():
        row = dict(zip(keys, values, strict=True), sample=sample, walks=len(items))
        for k in ("windows", "polls", "far_side", "far_point"):
            row[k] = sum(r[k] for r in items)
        for k in (*ERRORS, "along_mm", "reference_mm"):
            row[k] = np.mean([r[k] for r in items])
        totals.append(row)
    return walks, totals


def main(root, out):
    rows = [row for case in samples(root) for row in compare(*case)]
    walks, totals = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("polls", rows), ("walks", walks), ("summary", totals)):
        write(out / f"{name}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
