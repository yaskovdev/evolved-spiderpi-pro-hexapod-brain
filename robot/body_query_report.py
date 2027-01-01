"""Exp445. Open the survey and the six-leg outcomes only after fixing all point forecasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, Path as ZipPath

import numpy as np

from robot import approach_deadline_report as clocks, body_query_fit, first_path_report as prior
from robot import flank_report, leg_trial, path_maps_report as maps, view_route_trial as trial

BASES = (*prior.BASES, "straight")
APPROACHES = ("retry", "many", "points", "straight")
METRICS = prior.METRICS


def forecast(path):
    from robot import body_query as query

    with ZipFile(path) as z:
        choices = clocks.read([ZipPath(z, "exp445/fixed.tsv")])
        with np.load(BytesIO(z.read("exp445/forecasts.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], query.ROUTES)
            np.testing.assert_array_equal(a["fields"], query.FIELDS)
            scores = {(r, l, int(s)): (p, d) for (r, l, s), p, d in zip(
                a["keys"], a["risks"], a["lengths"], strict=True)}
    if len(choices) != 1024 or len(scores) != 882:
        raise ValueError("incomplete decision lock")
    return choices, scores


def diagnose(case, choice, scores, sites, reach, *, fields=None):
    from robot import body_query as query

    include_min = fields is None
    fields = query.FIELDS if include_min else fields
    risks, lengths = scores
    points, expected = query.queries(reach)
    np.testing.assert_allclose(lengths, expected, atol=1e-12, rtol=0.)
    y = body_query_fit.occupied(points, sites).reshape(points.shape[:2])
    if risks.shape != (len(fields), *y.shape) or not ((risks >= 0) & (risks <= 1)).all():
        raise ValueError("incomplete forecast")
    for method, values in zip(fields, risks, strict=True):
        if query.select(values, lengths) != choice[method]:
            raise ValueError("choice differs from forecasts")
    utility = -risks.max(axis=-1)
    methods = fields
    if include_min:
        if query.select(risks[0], lengths, 0.) != choice["min"]:
            raise ValueError("changed minimum-risk route")
        # Min changes only the tie band, not the ranking.
        methods = (*fields, "min")
        utility = np.vstack((utility, utility[0]))
    rank = maps.join(case, choice, (utility,), methods, query.ROUTES)
    case["straight"] = case["menus"][choice["schedule"]]["straight"]
    errors = np.square(risks - y).mean(axis=(1, 2))
    row = dict(step=int(choice["schedule"] != "turn"), occupied=y.sum(), clean=rank["clean"],
               post=rank["post"], wall=rank["wall"], pairs=rank["pairs"])
    for method, brier in zip(fields, errors, strict=True):
        row["brier_" + method] = brier
        row["rank_" + method] = rank[method]
    for method in (*APPROACHES, *methods):
        row["first_" + method] = int(case[method]["clean"]) if rank["clean"] else None
    return row


def collect(starts, choices, scores, survey, *, fields=None):
    from robot import body_query as query

    if choices.keys() != starts.keys() or scores.keys() != survey.keys():
        raise ValueError("unmatched decisions, outcomes or survey")
    groups, menus, rows = defaultdict(list), defaultdict(list), []
    for key, case in starts.items():
        room, layout, seed = key
        stream = layout.split("-")[1]
        choice = choices[key]
        scopes = [(stream, room), (stream, "all"), ("all", "all")]
        if key in scores:
            sites, reach = survey[key]
            info = diagnose(case, choice, scores[key], sites, reach, fields=fields)
            if info["step"]:
                scopes.append(("step", "all"))
            row = dict(room=room, layout=layout, seed=seed, **info)
            for scope in scopes:
                menus[scope].append(row)
        else:
            maps.join(case, choice, None, query.METHODS if fields is None else fields, query.ROUTES)
            case["straight"] = case["retry"]
        for scope in scopes:
            groups[scope].append(case)
        rows.append(dict(choice, **{m: case[m]["arm"] if choice["departure"] else "" for m in APPROACHES}))
    if len(groups["step", "all"]) != 212:
        raise ValueError("changed stepped population")
    return groups, menus, rows


def rates(menus, *, fields=None, primary="field", seed=445):
    from robot import body_query as query

    choices = query.METHODS if fields is None else fields
    fields = query.FIELDS if fields is None else fields
    measures = (("brier", fields), ("rank", fields), ("first", (*APPROACHES, *choices)))
    yield from menu_rates(menus, measures, primary, seed)


def menu_rates(menus, measures, primary, seed, *, extra=()):
    n = len(trial.SEEDS)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    for (stream, room), rows in menus.items():
        for metric, methods in measures:
            values = np.zeros((n, len(methods)))
            counts = np.zeros(n)
            for r in rows:
                if r[metric + "_" + primary] is not None:
                    i = trial.SEEDS.index(r["seed"])
                    counts[i] += 1
                    values[i] += [r[metric + "_" + m] for m in methods]
            draws = weights @ counts
            if not draws.all():
                raise ValueError("empty sampled denominator")
            totals = dict(zip(methods, values.T, strict=True))
            for base in methods:
                if base != primary:
                    totals[primary + "-" + base] = totals[primary] - totals[base]
            for arm, base in extra:
                totals[arm + "-" + base] = totals[arm] - totals[base]
            for method, v in totals.items():
                low, high = np.percentile((weights @ v) / draws, [2.5, 97.5])
                yield dict(stream=stream, room=room, metric=metric, method=method, n=int(counts.sum()),
                           draws=np.count_nonzero(counts), mean=v.sum() / counts.sum(), low=low, high=high)


def intervals(groups, contrasts, *, seed=445, metrics=METRICS):
    # Retain draws with no step in the bootstrap of the stepped subset.
    n = len(trial.SEEDS)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    for (stream, room), batch in groups.items():
        for arm, base in contrasts:
            delta = np.zeros((n, len(metrics)))
            for g in batch:
                i = trial.SEEDS.index(int(g["region"]["seed"]))
                delta[i] += [float(g[arm][k]) - float(g[base][k]) for k in metrics]
            lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
            for j, name in enumerate(metrics):
                yield dict(stream=stream, room=room, arm=arm, base=base, n=len(batch), metric=name,
                           net=delta[:, j].sum(), low=lo[j], high=hi[j])


def report(data, lock, expected, out):
    from robot import body_query as query, midpost_report
    from robot.mat_replay import write

    if sha256(lock.read_bytes()).hexdigest() != expected:
        raise ValueError("not the published decision lock")
    choices, scores = forecast(lock)
    starts, histories = prior.prior.load(data / "exp429.zip", data / "exp429-offers.zip")
    archive = data / "exp443.zip"
    if sha256(archive.read_bytes()).hexdigest() != clocks.REFERENCE:
        raise ValueError("not the published survey")
    with ZipFile(archive) as z:
        poses = prior.read_poses([ZipPath(z, "exp443/main/poses.tsv")])
        matched = prior.validate(starts, histories, poses, data / "exp442-fixed.zip")
        with np.load(BytesIO(z.read("exp443/main/survey.npz"))) as a:
            np.testing.assert_array_equal(a["keys"], list(matched))
            np.testing.assert_array_equal(a["routes"], query.ROUTES)
            survey = dict(zip(matched, zip(a["sites"], a["reaches"], strict=True), strict=True))
        groups, menus, routes = collect(starts, choices, scores, survey)
        complete = {k: v for k, v in groups.items() if k[0] != "step"}
        midpost_report.check_prior(ZipPath(z, "exp443/main/summary.tsv"), complete, METRICS, BASES,
                                   ignore=prior.METHODS)
    arms = (*BASES, *query.METHODS)
    contrasts = [("field", base) for base in arms if base != "field"]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "routes.tsv", routes)
    write(out / "menus.tsv", menus["all", "all"])
    write(out / "rates.tsv", list(rates(menus)))
    write(out / "summary.tsv", list(flank_report.totals(groups, METRICS, arms=arms)))
    write(out / "changes.tsv", list(maps.changes(groups, contrasts)))
    write(out / "intervals.tsv", list(intervals(groups, contrasts)))
    print(len(starts), "starts,", len(scores), "departures,", len(arms), "matched policies")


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
