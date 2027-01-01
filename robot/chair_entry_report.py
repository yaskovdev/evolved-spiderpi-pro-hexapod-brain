"""Exp461. Keep the decision made on board separate from the paths that worked in hindsight."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from robot import chair_entry_trial as trial, chair_report as report, chair_trial as old, chair_turn_report as turn


def comparisons():
    for arm in ("diagonal", "side"):
        for base in old.grid.ARMS:
            yield ("copy", base), ("copy", arm)
    yield ("copy", "diagonal"), ("copy", "side")


def choices(rows):
    from robot import chair_entry as entry

    ref = rows["joint"]
    possible = set()
    if ref["history"]:
        history = np.array(json.loads(ref["history"]), dtype=float)
        if (history.shape != (int(ref["depart"]) // 25, 20)
                or not np.array_equal(history[:, 0], np.arange(1, len(history) + 1) * 25)
                or not np.isfinite(np.delete(history, [11, 12], axis=1)).all()
                or not np.isfinite(history[-1]).all() or history[0, 17:].any()):
            raise ValueError("invalid decision history")
        possible = {a for a in entry.OPTIONS if int(rows[a]["clean"])}
    info = dict(departed=int(bool(ref["history"])), available=int(bool(possible)),
                rescued=int(ref["touch"]) * bool(possible), lost=int(ref["clean"]) * (not possible))
    for shape, prefix in (("side", "side"), ("diagonal", "diag")):
        signs = possible & {prefix + "left", prefix + "right"}
        unique = "straight" not in possible and len(signs) == 1
        chosen = rows[shape]["reused"]
        info[shape + "_available"] = int("straight" in possible or bool(signs))
        info[shape + "_unique"] = int(unique)
        info[shape + "_correct"] = int(unique and chosen in signs)
        info[shape + "_wrong"] = int(unique and chosen not in signs and chosen != "straight")
        info[shape + "_abstain"] = int(unique and chosen == "straight")
    return possible, info


def pair(left, right, identical):
    common = bool(left & right)
    split = bool(left and right)
    return dict(common=int(common), split=int(split), conflict=int(split and not common),
                identical=int(identical), same_common=int(identical and common),
                same_conflict=int(identical and split and not common))


def bounds(context, rows, weights):
    names = tuple(rows[0])
    counts = np.array([[r[k] for k in names] for r in rows])
    if weights is None:
        for i, name in enumerate(names):
            yield dict(context, metric=name, net=counts[:, i].sum(), low="", high="")
    else:
        yield from report.intervals(context, names, counts, weights)


def opportunities(groups, seeds, weights, arms):
    from robot import chair_room

    details, pairs, totals = [], [], []
    for stream, budget in product(old.STREAMS, old.BUDGETS):
        context = dict(stream=stream, budget=budget)
        by_room = {room: [] for room in (*chair_room.LAYOUTS, "moved", "pairs")}
        for seed in seeds:
            item = dict(context, seed=seed)
            paths, readings = {}, {}
            for room in chair_room.LAYOUTS:
                rows = {arm: groups[seed][room, stream, "ordinary", "copy", arm][budget] for arm in arms}
                paths[room], counts = choices(rows)
                readings[room] = rows["joint"]["history"]
                details.append(dict(item, layout=room, paths=",".join(sorted(paths[room])), **counts))
                by_room[room].append(counts)
            a, b = by_room["left"][-1], by_room["right"][-1]
            by_room["moved"].append({k: a[k] + b[k] for k in a})
            same = bool(readings["left"]) and readings["left"] == readings["right"]
            counts = pair(paths["left"], paths["right"], same)
            pairs.append(dict(item, **counts))
            by_room["pairs"].append(counts)
        for room, rows in by_room.items():
            totals.extend(bounds(dict(context, layout=room), rows, weights))
    return dict(opportunities=details, shared=pairs, bounds=totals)


def main(directory, source, out, shards, pilot):
    old.base.calibrated(directory)
    from robot import chair_entry as entry
    from robot.mat_replay import write

    seeds = old.PILOT if pilot else old.SEEDS
    extra = (*entry.OPTIONS, *entry.SHAPES)
    arms = (*old.grid.ARMS, *extra)
    groups = report.collect(directory, shards, seeds, validate=trial.check, joint_variants=extra)
    turn.controls(groups, source, delays=trial.DELAYS)
    weights = None if pilot else report.bootstrap(seeds, 461)
    plans = opportunities(groups, seeds, weights, arms)
    report.export(out, groups, seeds, weights, policies=tuple(("copy", a) for a in arms),
                  contrasts=comparisons, extra=turn.PLACES, delays=trial.DELAYS)
    for name, rows in plans.items():
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="combined exp459 report")
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.source, args.out, args.shards, args.pilot)
