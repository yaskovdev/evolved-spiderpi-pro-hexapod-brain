"""Exp388. Contrast estimates within a gait and gaits within an estimate on the same draws."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import decoy_report, frozen_sweep_report, leg_trial, stance_report, stance_trial
from robot import stride_model, stride_replay, stride_trial as trial

ARMS = (*stance_trial.CONTROLS, "in20", *trial.CASES)
CONTRASTS = tuple((a, b) for a in trial.CASES for b in ARMS if a != b)


def travel(path, pilot):
    from robot import guard_report, region_report

    rows = guard_report.read(path / "travel.tsv")
    index = {(*region_report.key(r), r["gait"]): r for r in rows}
    keys = list(stance_trial.prior.keys(pilot))
    if len(rows) != len(index) or set(index) != {(*k, g) for g in stride_model.GAITS for k in keys}:
        raise ValueError("missing or repeated travel replay")
    seeds = sorted({k[2] for k in keys})
    n = len(seeds)
    weights = np.random.default_rng(388).multinomial(n, np.full(n, 1. / n), size=10000)
    for gait in stride_model.GAITS:
        values = np.zeros((n, len(stride_replay.ESTIMATES)))
        walks = np.zeros(n)
        seconds = departures = 0
        for key in keys:
            row = index[*key, gait]
            t = int(row["seconds"])
            departures += bool(row["departure"])
            if t:
                i = seeds.index(key[2])
                walks[i] += 1
                seconds += t
                values[i] += [float(row[k]) for k in stride_replay.ESTIMATES]
        rms = 1000 * np.sqrt(values.sum(axis=0) / walks.sum())
        draws = 1000 * np.sqrt((weights @ values) / (weights @ walks)[:, None])
        for i, name in enumerate(stride_replay.ESTIMATES):
            for j, base in enumerate(stride_replay.ESTIMATES[:i]):
                low, high = np.percentile(draws[:, i] - draws[:, j], [2.5, 97.5])
                yield dict(gait=gait, estimate=name, base=base, n=len(keys), departures=departures,
                           walks=int(walks.sum()), seconds=seconds, rms_mm=rms[i], base_mm=rms[j],
                           change_mm=rms[i] - rms[j], low=low, high=high)


def collect(directory, out, pilot):
    from robot import region_report, return_body

    sets = stance_report.collect(directory, stride_replay.previous(directory, pilot), pilot)
    _, groups = stance_trial.index(directory, out, pilot, arms=trial.CASES)
    frozen_sweep_report.join(out, groups, extras=())
    for (_, layout), batch in sets.items():
        if layout == "busy":
            continue
        for g in batch:
            key = region_report.key(g["spinhold"])
            for arm, row in groups.pop(key).items():
                event = row["audit"]
                ticks = round(return_body.HZ * float(row["seconds"]))
                if (int(event["ticks"]) != ticks or event["prefix"] != (row["change"] or event["ticks"])
                        or row["change"] != g["in20"]["change"]):
                    raise ValueError("wrong departure or motor clock")
                g[arm] = stance_report.score(row)
    if groups:
        raise ValueError("unpaired motions")
    return sets


def report(directory, paths, out, pilot):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    errors = list(travel(paths, pilot))
    sets = collect(directory, out, pilot)
    totals, flows = [], []
    for (condition, layout), batch in sets.items():
        key = dict(condition=condition, layout=layout, n=len(batch))
        for arm in ARMS:
            values = {k: sum(float(g[arm][k]) for g in batch) for k in stance_report.METRICS}
            totals.append(dict(**key, arm=arm, **values))
            if layout == "busy" and condition.startswith("both-"):
                print(condition, arm, *(int(values[k]) for k in stance_report.METRICS[:5]), round(values["contact_s"], 3))
        for arm, base in CONTRASTS:
            counts = defaultdict(int)
            for g in batch:
                decoy_report.transitions(counts, g[base], g[arm])
            flows.append(dict(**key, arm=arm, base=base, **counts))
    intervals = width_pair_report.intervals(sets, seed=388, contrasts=CONTRASTS, metrics=stance_report.METRICS)
    for name, rows in (("errors", errors), ("summary", totals), ("flows", flows), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.paths, args.out, args.pilot)
