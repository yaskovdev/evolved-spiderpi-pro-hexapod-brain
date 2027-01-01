"""Exp448. Measure swept counts and six-leg returns only after freezing the forecasts."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import Path as ZipPath

import numpy as np

from robot import approach_deadline_report as clocks, body_query_report as query, flank_report, leg_trial
from robot import query_deadline_report as prior

REFERENCE = "fe461d328182ee4d1d0b635553d4c1db659908f803892a1a1576f3341c1536bb"
DEADLINES = ("short", "finish")


def locked(path, expected, number, methods, choose, *, predictors=None):
    from robot import body_query

    with prior.archive(path, expected) as z:
        rows = clocks.read([ZipPath(z, f"exp{number}/fixed.tsv")])
        scores = {}
        with np.load(BytesIO(z.read(f"exp{number}/forecasts.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], body_query.ROUTES)
            np.testing.assert_array_equal(a["methods"], methods)
            if predictors is not None:
                np.testing.assert_array_equal(a["predictors"], predictors)
            for (room, layout, seed), values, lengths in zip(a["keys"], a["scores"], a["lengths"], strict=True):
                key = room, layout, int(seed)
                if key in scores or any(rows[key][m] != v for m, v in choose(values, lengths).items()):
                    raise ValueError("duplicate menu or changed choice")
                scores[key] = values, lengths
    if len(rows) != 1024 or len(scores) != 882 or scores.keys() != {k for k, r in rows.items() if r["inputs"]}:
        raise ValueError("unmatched menus or departures")
    return rows, scores


def diagnose(key, row, scores, sites, reach):
    from robot import body_query, swept_count as count

    predicted, lengths = scores
    points, expected = body_query.queries(reach)
    np.testing.assert_allclose(lengths, expected, rtol=0., atol=1e-12)
    if sites.shape != (4, 2) or not np.isfinite(sites).all():
        raise ValueError("missing survey")
    truth = count.actual(points, sites)
    room, layout, seed = key
    info = dict(room=room, layout=layout, seed=seed, mean=truth.mean(), minimum=truth.min(),
                agree=int(row["tube"] == row["coarse"]))
    for method, values in zip(count.METHODS, predicted, strict=True):
        i = body_query.ROUTES.index(row[method])
        info["mse_" + method] = np.square(values - truth).mean()
        info["forecast_" + method] = values[i]
        info["observed_" + method] = truth[i]
        info["clear_" + method] = int(not truth[i])
    return info


def measure(data, rows, scores, describe):
    from robot import body_query

    groups = defaultdict(list)
    with prior.archive(data / "exp443.zip", clocks.REFERENCE) as z:
        poses = clocks.read([ZipPath(z, "exp443/main/poses.tsv")])
        if poses.keys() != rows.keys() or any(poses[k][f] != r[f] for k, r in rows.items()
                                              for f in ("schedule", "inputs", "departure")):
            raise ValueError("different surveyed departure")
        with np.load(BytesIO(z.read("exp443/main/survey.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], body_query.ROUTES)
            keys = [(r, l, int(s)) for r, l, s in a["keys"]]
            if len(keys) != len(scores) or set(keys) != scores.keys():
                raise ValueError("different survey population")
            for key, sites, reach in zip(keys, a["sites"], a["reaches"], strict=True):
                info = describe(key, rows[key], scores[key], sites, reach)
                room, layout, _ = key
                stream = layout.split("-")[1]
                motion = "turn" if rows[key]["schedule"] == "turn" else "step"
                for scope in ((stream, room), (stream, "all"), ("all", "all"), (motion, "all")):
                    groups[scope].append(info)
    return groups


def by_room(groups):
    from robot import view_route_trial

    for room in view_route_trial.ROOMS:
        groups["all", room] = groups["native", room] + groups["block", room]


def outcomes(data, rows, methods, reference, checksum, deadlines, *, room_totals=False):
    from robot import midpost_report

    with prior.archive(data / f"exp{reference}.zip", checksum) as z:
        original = clocks.read([ZipPath(z, f"exp{reference}/main/routes.tsv")])
        if original.keys() != rows.keys():
            raise ValueError("changed starts")
        common = ("room", "layout", "seed", "schedule", "departure", "inputs")
        controls = tuple(k for k in next(iter(original.values())) if k not in common)
        if set(controls).intersection(methods):
            raise ValueError("new choice would overwrite a control")
        for key, old in original.items():
            if any(rows[key][k] != old[k] for k in common):
                raise ValueError("different sensor history")
            rows[key].update(old)
        groups, pairs = prior.collect(data, rows, (*controls, *methods))
        if room_totals:
            by_room(groups)
        bases = (*clocks.study.BASES, *controls)
        labels = [clocks.label(c, a) for c in deadlines for a in bases]
        midpost_report.check_prior(ZipPath(z, f"exp{reference}/main/summary.tsv"), groups, clocks.METRICS, labels)
    return groups, [r for r in pairs if r["clock"] in DEADLINES], (*bases, *methods)


def walks(batch, methods):
    for g in batch:
        for clock in DEADLINES:
            for method in methods:
                r = g[clocks.label(clock, method)]
                yield dict(room=r["room"], layout=r["layout"], seed=r["seed"], clock=clock, arm=method,
                           route=r["arm"], **{k: r[k] for k in ("digest", "stop", "part", "obstacle", "first_s",
                                                              *clocks.METRICS)})


def tables(out, rows, menus, results, *, primary, measures, selected, seed, extra=()):
    from robot.mat_replay import write

    groups, pairs, arms = results
    labels = [clocks.label(c, a) for c in DEADLINES for a in arms]
    comparisons = [(clocks.label(c, primary), clocks.label(c, b)) for c in DEADLINES for b in arms if b != primary]
    comparisons.extend((clocks.label(c, a), clocks.label(c, b)) for c in DEADLINES for a, b in extra)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "routes.tsv", list(rows.values()))
    write(out / "menus.tsv", menus["all", "all"])
    write(out / "rates.tsv", list(query.menu_rates(menus, measures, primary, seed, extra=extra)))
    write(out / "summary.tsv", list(flank_report.totals(groups, clocks.METRICS, arms=labels)))
    write(out / "walks.tsv", list(walks(groups["all", "all"], selected)))
    write(out / "pairs.tsv", pairs)
    write(out / "changes.tsv", list(query.maps.changes(groups, comparisons)))
    write(out / "intervals.tsv", list(query.intervals(groups, comparisons, seed=seed)))
    print(len(rows), "starts,", len(menus["all", "all"]), "menus,", len(pairs), "paired decisions at two clocks")
    return comparisons


def report(data, lock, expected, out):
    from robot import swept_count as count

    rows, scores = locked(lock, expected, 448, count.METHODS, count.choose)
    menus = measure(data, rows, scores, diagnose)
    results = outcomes(data, rows, count.METHODS, 447, REFERENCE, clocks.CLOCKS)
    measures = [(k, count.METHODS) for k in ("mse", "forecast", "observed", "clear")]
    tables(out, rows, menus, results, primary="tube", measures=measures,
           selected=("retry", "field", "min", *count.METHODS), seed=448)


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
