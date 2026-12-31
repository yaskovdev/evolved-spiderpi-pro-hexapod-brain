"""Exp396. At the departure, did distinguishing two rooms require a longer history?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import flank_report, flank_trial as trial, leg_trial

OPTIONS = ("spinhold", *trial.WIDE)


def regions(left, right):
    a, b = ({p for p in OPTIONS if int(g[p]["clean"])} for g in (left, right))
    conflict = bool(a and b and not a & b)
    strong = conflict and all(int(other[p]["touch"]) for own, other in ((a, right), (b, left)) for p in own)
    return dict(left_clean=",".join(sorted(a)), right_clean=",".join(sorted(b)),
                unsolved=int(not a or not b), common=int(bool(a & b)), conflict=int(conflict), strong=int(strong))


def sweep(history):
    from robot import return_scan

    reports, views, _ = history
    return views[-1, :1], reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11], views[-1, 11:13]


def compare(left, right, x, y):
    from robot import post_pair_report, return_scan

    same = post_pair_report.same_inputs
    source = same(sweep(left), sweep(right))
    full = same(left, right)
    inputs = np.array_equal(x, y)
    if full and not source or source and not inputs:
        raise ValueError("different output from the same observations")
    layer = "inputs" if not inputs else "sweep" if not source else "history" if not full else "same"
    result = dict(layer=layer, sector=None, echo=None, between=None, initial=None)
    if not source:
        return result
    count = len(left[1]) - len(return_scan.LOOKS)
    rate = return_scan.RATE
    # The sweep starts just after the last old whole second. The initial sonar sample is at t=0.
    delta = abs(left[0][:count * rate + 1, 3] - right[0][:count * rate + 1, 3])
    intermediate = np.arange(len(delta)) % rate != 0
    sectors = abs(left[1][:count, 4:11] - right[1][:count, 4:11])
    result.update(sector=sectors.max(initial=0.), echo=delta[rate::rate].max(initial=0.),
                  between=delta[intermediate].max(initial=0.), initial=delta[0])
    return result


def replay(histories, predict):
    from robot import echo_clock, rank_routes

    for key, history in histories.items():
        reports, views, commands = history
        if not np.array_equal(views[:, 0], np.arange(1, len(views) + 1) * echo_clock.HZ):
            raise ValueError("misaligned sweep")
        if commands.shape != (int(views[-1, 0]), 3) or not np.isfinite(reports).all():
            raise ValueError("wrong prefix at departure")
        scan = rank_routes.replay(history, predict)
        if scan.inputs.shape != (22, 48) or not np.isfinite(scan.inputs).all():
            raise ValueError("invalid Rank inputs")
        yield key, scan.inputs, scan.choice, scan.goal, scan.original


def paired(mode, stream, seed, cases, histories, inputs):
    keys = [(f"view-mid-{mode}", f"{side}-{stream}", seed) for side in ("left", "right")]
    a, b = keys
    left, right = cases[a], cases[b]
    rank = [g["rank"]["arm"] for g in (left, right)]
    evidence = dict(layer="no_pair", sector=None, echo=None, between=None, initial=None)
    if a in histories and b in histories:
        evidence = compare(histories[a], histories[b], inputs[a], inputs[b])
        if evidence["layer"] != "inputs" and rank[0] != rank[1]:
            raise ValueError("changed Rank choice at identical inputs")
    return dict(condition=f"{mode}-{stream}", seed=seed, departed=sum(k in histories for k in keys),
                left_rank=rank[0], right_rank=rank[1], **regions(left, right), **evidence)


def counts(row):
    active = row["conflict"] and row["layer"] in ("history", "same")
    fields = {k: row[k] for k in ("unsolved", "common", "conflict", "strong")}
    for layer in ("no_pair", "inputs", "sweep", "history", "same"):
        fields[layer] = int(row["layer"] == layer)
        fields["conflict_" + layer] = fields[layer] * row["conflict"]
    for suffix, cutoff in (("", 0.), ("10", .1)):
        sector, echo, between = [bool(active and row[k] > 0 and row[k] >= cutoff)
                                 for k in ("sector", "echo", "between")]
        fields.update({name + suffix: int(value) for name, value in (
            ("sector", sector), ("echo", echo), ("either", sector or echo),
            ("extra", between and not (sector or echo)))})
    return fields


def shadows(archive, histories, row):
    """Check the source of the extra 5 Hz distinctions, not a measurement available to Rank."""
    from robot import echo_clock, mirror_trial, return_scan, weak_audit

    mode, stream = row["condition"].split("-")
    if mode != "both" or not counts(row)["extra10"]:
        return
    seed = row["seed"]
    keys = [(f"view-mid-{mode}", f"{side}-{stream}", seed) for side in ("left", "right")]
    a, b = (histories[k][0][:-return_scan.BLOCK, 3] for k in keys)
    samples = np.flatnonzero(abs(a - b) >= .10)
    if np.any(samples % return_scan.RATE == 0):
        raise ValueError("not just between decisions")
    poses, ranges = [], []
    for key in keys:
        with np.load(archive / mirror_trial.filename(key)) as z:
            signal = z["spinhold_signal"][samples]
            np.testing.assert_array_equal(signal[:, :4], histories[key][0][samples])
            poses.append(z["spinhold_q"][samples * echo_clock.EVERY])
            ranges.append(signal[:, 4])
    np.testing.assert_array_equal(*poses)
    reference = []
    for side in trial.ROOMS:
        start, posts, _, _ = trial.draw(seed, f"{side}-{stream}")
        distance, post, _ = weak_audit.forecast(poses[0], start, posts, mode)
        if post.any():
            raise ValueError("a post returned a direct echo")
        reference.append(distance)
    np.testing.assert_allclose(reference[1:], ranges, rtol=0., atol=1e-10)
    for i, sample in enumerate(samples):
        gate, left, right = (r[i] for r in reference)
        if not gate == min(left, right) < max(left, right):
            raise ValueError("not a shadow of the gate-only wall return")
        yield dict(condition=row["condition"], seed=seed, seconds=sample / return_scan.RATE,
                   left=a[sample], right=b[sample], open_raw=gate, left_raw=left, right_raw=right)


def intervals(pairs):
    n = len(trial.SEEDS)
    weights = np.random.default_rng(396).multinomial(n, np.full(n, 1. / n), size=10000)
    for name in sorted({r["condition"] for r in pairs}):
        batch = [r for r in pairs if r["condition"] == name]
        if [r["seed"] for r in batch] != list(trial.SEEDS):
            raise ValueError("need each pair once in draw order")
        rows = [counts(r) for r in batch]
        values = np.array([list(row.values()) for row in rows])
        low, high = np.percentile(weights @ values, [2.5, 97.5], axis=0)
        for metric, total, a, b in zip(rows[0], values.sum(axis=0), low, high, strict=True):
            yield dict(condition=name, metric=metric, n=n, count=total, low=a, high=b)


def report(directory, archive, out):
    leg_trial.controller(directory)
    from robot import guard_report, post_pair_report, rank_fit
    from robot.mat_replay import write

    histories = post_pair_report.load(archive / "histories.npz")
    with np.load(directory.parent / "exp360/models.npz") as data:
        predict = rank_fit.Predictor(data, "rank")
    decisions = list(replay(histories, predict))
    cases, sets, joint, _ = flank_report.collect(archive, False)
    inputs = {}
    for key, x, route, goal, bend in decisions:
        ref = cases[key]["spinhold"]
        if (route, goal, bend) != (ref["rank"], int(ref["goal"]), float(ref["bend"])):
            raise ValueError(f"wrong route from history: {key}")
        inputs[key] = x
    print(len(inputs), "departures reproduced on", len(cases), "starts", flush=True)
    if len(inputs) != 1440 or len(cases) != 1536:
        raise ValueError("incomplete exp383 archive")
    for name, table, metrics in (("summary", sets, flank_report.METRICS), ("joint", joint, flank_report.PAIRED)):
        totals = list(flank_report.totals(table, metrics))
        old = guard_report.read(archive / f"{name}.tsv")
        if old != [{k: str(v) for k, v in row.items()} for row in totals]:
            raise ValueError(f"changed {name} scores")

    pairs = [paired(mode, stream, seed, cases, histories, inputs)
             for mode, stream, seed in product(trial.MODES, trial.STREAMS, trial.SEEDS)]
    results = list(intervals(pairs))
    samples = [s for row in pairs for s in shadows(archive, histories, row)]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "pairs.tsv", pairs)
    write(out / "intervals.tsv", results)
    write(out / "shadows.tsv", samples)
    for r in results:
        if r["metric"] in ("conflict", "strong", "either10"):
            print(r["condition"], r["metric"], r["count"], r["low"], r["high"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360")
    parser.add_argument("archive", type=Path, help="exp383")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.archive, args.out)
