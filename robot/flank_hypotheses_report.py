"""Exp451. Compare the two actual walks, separating repeated inputs from different observations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import approach_deadline_report as clocks, body_query_fit, body_query_report, flank_hypotheses as study
from robot import flank_report, leg_trial, swept_count_report as prior, view_route_fixed

REFERENCE = "a118027d0df3350bea6e02e68ff2ad21efe309b91bbc249b3fbee10d74b92974"
SELECTED = ("retry", "min", "peak", "mixed", *study.METHODS)
PAIRED = (*flank_report.PAIRED, "opposite")


def diagnose(key, row, scores, sites, reach):
    from robot import body_query

    values, lengths = scores
    points, expected = body_query.queries(reach)
    np.testing.assert_allclose(lengths, expected, atol=1e-12, rtol=0.)
    if sites.shape != (4, 2) or not np.isfinite(sites).all():
        raise ValueError("missing survey")
    occupied = body_query_fit.occupied(points, sites).reshape(points.shape[:2])
    clear = ~occupied.any(axis=1)
    room, layout, seed = key
    info = dict(room=room, layout=layout, seed=seed, occupied=occupied.sum(), available=clear.sum())
    peaks = values[:2].max(axis=2)
    for method in study.METHODS:
        i = body_query.ROUTES.index(row[method])
        info["clear_" + method] = int(clear[i])
        info["left_" + method], info["right_" + method] = peaks[:, i]
    return info


def together(left, right):
    opposite = int(left["clean"]) * int(right["touch"]) + int(right["clean"]) * int(left["touch"])
    neither = (1 - int(left["clean"])) * (1 - int(right["clean"]))
    return dict(**flank_report.together(left, right), opposite=opposite, neither_clean=neither)


def matched(groups, rows, labels):
    starts = {}
    sides, pairs = defaultdict(list), defaultdict(list)
    for g in groups["all", "all"]:
        r = g["retry"]
        key = r["room"], r["layout"], int(r["seed"])
        if key in starts:
            raise ValueError("duplicate paired start")
        starts[key] = g
        sides[r["layout"].split("-")[0], "all"].append(g)
    if rows.keys() != starts.keys():
        raise ValueError("different paired starts")
    for draw, room, stream, (a, b) in view_route_fixed.pairs(starts):
        left, right = (rows[room, f"{side}-{stream}", draw]["inputs"] for side in ("left", "right"))
        if bool(left) != bool(right):
            raise ValueError("unpaired departures")
        if left:
            same = "identical" if left == right else "different"
            pairs[same, "all"].append({arm: together(a[arm], b[arm]) for arm in labels})
    if len(pairs["identical", "all"]) != 96 or len(pairs["different", "all"]) != 345:
        raise ValueError("different paired populations")
    return sides, pairs


def report(data, lock, expected, out):
    from robot.mat_replay import write

    rows, scores = prior.locked(lock, expected, 451, study.METHODS, study.choose, predictors=study.FITS)
    menus = prior.measure(data, rows, scores, diagnose)
    prior.by_room(menus)
    results = prior.outcomes(data, rows, study.METHODS, 450, REFERENCE, prior.DEADLINES, room_totals=True)
    groups, _, arms = results
    labels = [clocks.label(c, a) for c in prior.DEADLINES for a in arms]
    sides, pairs = matched(groups, rows, labels)
    comparisons = [(clocks.label(c, "bothsides"), clocks.label(c, arm))
                   for c in prior.DEADLINES for arm in arms if arm != "bothsides"]
    prior.tables(out, rows, menus, results, primary="bothsides", measures=[("clear", study.METHODS)],
                 selected=SELECTED, seed=451)
    for name, sets, metrics in (("sides", sides, clocks.METRICS), ("joint", pairs, PAIRED)):
        write(out / f"{name}.tsv", list(flank_report.totals(sets, metrics, arms=labels)))
        ci = body_query_report.intervals(sets, comparisons, seed=451, metrics=metrics)
        write(out / f"{name}_intervals.tsv", list(ci))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("expected", help="published SHA-256 of the pre-outcome lock")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.lock, args.expected, args.out)
