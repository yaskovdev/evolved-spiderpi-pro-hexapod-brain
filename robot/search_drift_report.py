"""Exp446. Score fixed choices on complete paths and measure registration on independent poll replays."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from robot import body_query_report as prior, first_path_report, leg_trial, post_ambiguity_report
from robot import search_drift as drift, search_drift_lock
from robot import view_route_trial as trial


def locked(path, expected):
    from robot import body_query

    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("expected the published exp446 lock")
    with ZipFile(path) as z:
        choices = prior.clocks.read([ZipPath(z, "exp446/fixed.tsv")])
        with np.load(BytesIO(z.read("exp446/forecasts.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], body_query.ROUTES)
            np.testing.assert_array_equal(a["methods"], drift.METHODS)
            paths = np.split(a["xy"], a["ends"][:-1])
            forecasts = {(r, l, int(s)): (p, x) for (r, l, s), p, x in zip(a["keys"], a["risks"], paths, strict=True)}
    if len(choices) != 1024 or len(forecasts) != 882 or sum(map(len, paths)) != 98417:
        raise ValueError("changed history population")
    return choices, forecasts


def replays(shards):
    result = {}
    for path in shards:
        with np.load(path) as a:
            positions = np.split(a["xy"], a["ends"][:-1])
            for (room, layout, seed), stamp, digest, q0, q1, xy in zip(
                    a["keys"], a["inputs"], a["digests"], a["initial"], a["final"], positions, strict=True):
                tag = room, layout, int(seed)
                if tag in result or not np.isfinite(xy).all():
                    raise ValueError(f"overlapping or invalid survey: {tag}")
                np.testing.assert_array_equal(xy[[0, -1]], [q0[:2], q1[:2]])
                result[tag] = stamp, digest, q0, q1, xy
    return result


def errors(estimated, yaw, actual, initial, final):
    from robot.path_correction import axes

    if actual.shape != (len(estimated), 2) or estimated.shape[1:] != (len(drift.METHODS) - 1, 2):
        raise ValueError("different number of polls or position estimates")
    reference = (actual[-1] - actual) @ axes(final)
    relative = (estimated[-1] - estimated) @ axes(yaw)
    registration = np.linalg.norm(relative - reference[:, None], axis=2).mean(axis=0)
    endpoint = (actual[-1] - actual[0]) @ axes(initial)
    return 100 * registration, 100 * np.linalg.norm(estimated[-1] - estimated[0] - endpoint, axis=1)


def movements(matched, forecasts, choices, poses, survey):
    from robot import settle_trial

    if survey.keys() != matched.keys():
        raise ValueError("unmatched survey starts")
    for tag, (q, (samples, _, _)) in matched.items():
        room, layout, seed = tag
        stamp, digest, start, end, xy = survey[tag]
        if stamp != choices[tag]["inputs"] or digest != poses[tag]["digest"]:
            raise ValueError(f"changed replay: {tag}")
        np.testing.assert_array_equal(end, q)
        estimates = forecasts[tag][1]
        np.testing.assert_array_equal(estimates[:, 0], samples[:, :2])
        np.testing.assert_array_equal(estimates[:, 1], 0.)
        angles = np.radians([settle_trial.heading(start), settle_trial.heading(end)])
        mean, last = errors(estimates, samples[-1, 2], xy, *angles)
        row = dict(room=room, layout=layout, seed=seed, step=int(choices[tag]["schedule"] != "turn"), polls=len(xy))
        for name, x, y in zip(drift.METHODS[:-1], mean, last, strict=True):
            row["mean_" + name] = x
            row["last_" + name] = y
        yield row


def movement_stats(rows):
    n = len(trial.SEEDS)
    weights = np.random.default_rng(446).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    for step in (0, 1):
        batch = [r for r in rows if r["step"] == step]
        ids = [trial.SEEDS.index(r["seed"]) for r in batch]
        count = np.bincount(ids, minlength=n)
        totals = {}
        for m in drift.METHODS[:-1]:
            totals[m] = np.bincount(ids, weights=[r["mean_" + m] for r in batch], minlength=n)
        draws = weights @ count
        if not draws.all():
            raise ValueError("no departures in a resample")
        for m, v in totals.items():
            delta = totals["plus"] - v
            ci = np.percentile((weights @ delta) / draws, [2.5, 97.5])
            yield dict(step=step, method=m, n=len(batch), draws=np.count_nonzero(count), mean_cm=v.sum() / len(batch),
                       median_end_cm=np.median([r["last_" + m] for r in batch]), plus_delta_cm=delta.sum() / len(batch),
                       low=ci[0], high=ci[1], reduction=-delta.sum() / v.sum())


def report(data, lock, expected, out, shards):
    from robot import body_query, flank_report, midpost_report
    from robot.mat_replay import write

    choices, forecasts = locked(lock, expected)
    reference = data / "exp445-fixed.zip"
    if sha256(reference.read_bytes()).hexdigest() != search_drift_lock.REFERENCE:
        raise ValueError("expected exp445 lock")
    old, _ = prior.forecast(reference)
    for tag, row in choices.items():
        if any(row[k] != old[tag][k] for k in ("departure", "inputs", "field", "yaw")):
            raise ValueError("changed Field or Yaw")
    starts, histories = post_ambiguity_report.load(data / "exp429.zip", data / "exp429-offers.zip")
    archive = data / "exp443.zip"
    if sha256(archive.read_bytes()).hexdigest() != prior.clocks.REFERENCE:
        raise ValueError("expected original departure poses")
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        poses = first_path_report.read_poses([ZipPath(z, "exp443/main/poses.tsv")])
        matched = first_path_report.validate(starts, histories, poses, data / "exp442-fixed.zip")
        if matched.keys() != forecasts.keys():
            raise ValueError("wrong departure keys")
        if shards:
            rows = list(movements(matched, forecasts, choices, poses, replays(shards)))
            write(out / "motion.tsv", rows)
            write(out / "errors.tsv", list(movement_stats(rows)))
            print(len(rows), "matched departures,", sum(r["polls"] for r in rows), "polls")
            return
        with np.load(BytesIO(z.read("exp443/main/survey.npz"))) as a:
            np.testing.assert_array_equal(a["keys"], list(matched))
            survey = dict(zip(matched, zip(a["sites"], a["reaches"], strict=True), strict=True))
        scores = {k: (v[0], body_query.queries(survey[k][1])[1]) for k, v in forecasts.items()}
        groups, menus, routes = prior.collect(starts, choices, scores, survey, fields=drift.METHODS)
        complete = {k: v for k, v in groups.items() if k[0] != "step"}
        midpost_report.check_prior(ZipPath(z, "exp443/main/summary.tsv"), complete, prior.METRICS, prior.BASES,
                                   ignore=first_path_report.METHODS)
    groups["turn", "all"] = [starts[k] for k in matched if choices[k]["schedule"] == "turn"]
    menus["turn", "all"] = [r for r in menus["all", "all"] if not r["step"]]
    arms = (*prior.BASES, *drift.METHODS)
    contrasts = [(m, b) for m in ("plus", "refit") for b in arms if m != b]
    write(out / "routes.tsv", routes)
    write(out / "menus.tsv", menus["all", "all"])
    write(out / "rates.tsv", list(prior.rates(menus, fields=drift.METHODS, primary="plus", seed=446)))
    write(out / "summary.tsv", list(flank_report.totals(groups, prior.METRICS, arms=arms)))
    write(out / "changes.tsv", list(prior.maps.changes(groups, contrasts)))
    write(out / "intervals.tsv", list(prior.intervals(groups, contrasts, seed=446)))
    print(len(starts), "starts,", len(matched), "departures,", len(arms), "policies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("expected", help="published SHA-256 of the pre-outcome lock")
    parser.add_argument("out", type=Path)
    parser.add_argument("--polls", nargs="+", type=Path, help="measure motion instead of route outcomes")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.lock, args.expected, args.out, args.polls)
