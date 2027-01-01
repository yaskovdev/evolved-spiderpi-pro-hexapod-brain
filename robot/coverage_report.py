"""Exp457. Separate opportunities for two reports from the landed outcomes, on paired starts."""
import argparse
from collections import defaultdict
from itertools import groupby, product
from pathlib import Path

import numpy as np

from robot import command_feedback, coverage_trial as trial, feedback_trial as base, phase_report
from robot import placement_trial as grid, sight_opportunities as sight


def check_slots(out, groups, turns):
    from robot import echo_clock, guard_report, view_coverage
    from spider import mat_slam

    expected = {(*key, a) for key in groups for a in ("spinhold", *view_coverage.MODES)}

    def key(r):
        return int(r["seed"]), r["layout"], r["delays"], r["arm"]

    for k, slots in groupby(guard_report.read(out / "slots.tsv"), key):
        expected.remove(k)
        row = groups[k[:-1]][k[-1]]
        n = int(row["search_seconds"])
        switch = int(row["switch"] or 0)
        seen = {stage: [] for stage in sight.STAGES}
        copied = 0
        for i, r in zip(range(1, n + 1), slots, strict=True):
            end = i * echo_clock.HZ
            if int(r["second"]) != i or not end - echo_clock.HZ < int(r["exposure"]) <= end:
                raise ValueError("missing or misplaced frame")
            for stage in seen:
                if int(r[stage + "_ticks" if stage in ("place", "path") else stage]):
                    seen[stage].append(i)
            copied += int(r["copied"]) and not int(r["raw"])
            if switch and i >= switch and not seen["usable"] and k[-1] in ("age", "pair"):
                turns.pop((*k, i))
        if copied != int(row["copied_misses"]):
            raise ValueError("wrong repeated miss count")
        for stage, seconds in seen.items():
            pair = any(b - a <= mat_slam.EXPIRE for a, b in zip(seconds, seconds[1:]))
            if len(seconds) != int(row[stage]) or pair != int(row[stage + "_pair"]):
                raise ValueError("wrong observation pair")
    if expected or turns:
        raise ValueError("unmatched slots or forecasts")


def collect(source, out, seeds):
    from robot import guard_report, view_coverage

    old = trial.baseline(source, seeds)
    groups = {key: {} for key in product(seeds, base.client.WATCHES, command_feedback.DELAYS)}
    turns = {}
    if (out / "forecasts.tsv").exists():
        for r in guard_report.read(out / "forecasts.tsv"):
            key = int(r["seed"]), r["layout"], r["delays"], r["arm"], int(r["second"])
            scores = [int(r[f"score_{i}"]) for i in range(25)]
            if key in turns or scores.index(max(scores)) != int(r["choice"]):
                raise ValueError("duplicate forecast or incorrect choice")
            turns[key] = r
    for r in guard_report.read(out / "motions.tsv"):
        s, w, d, a = int(r["seed"]), r["layout"], r["delays"], r["arm"]
        g = groups[s, w, d]
        if a in g or int(r["cell"]) != base.cell(s):
            raise ValueError("duplicate walk or wrong placement")
        g[a] = r
        if a in grid.ARMS:
            ref = old[s].pop((d, w, a))
            if any(str(ref[k]) != v for k, v in r.items() if k in ref):
                raise ValueError("changed exp454 control")
        if (int(r["hit"]) != (r["stop"] == "rest" and float(r["loaded"]) >= .5)
                or int(r["clean"]) != (int(r["hit"]) and not int(r["touch"]))
                or int(r["any_load"]) != (int(r["walking_ms"]) + int(r["lowering_ms"]) > 0)
                or int(r["any_clean"]) != (int(r["any_load"]) and not int(r["touch"]))
                or int(r["touch"]) != (float(r["contact_s"]) > 0.)
                or int(r["checked"]) != int(r["decisions"]) or int(r["confirmed"]) != (r["reason"] == "confirmed")
                or int(r["confirmed"]) > int(r["usable_pair"]) or r["first_move"] and not r["first_request"]):
            raise ValueError("inconsistent search or contact records")
    if any(old.values()):
        raise ValueError("unmatched controls")
    for g in groups.values():
        if set(g) != set((*grid.ARMS, *view_coverage.MODES)):
            raise ValueError("incomplete comparison")
        if len({g[k]["switch"] for k in view_coverage.MODES}) != 1:
            raise ValueError("inconsistent switch across policies")
        for a in view_coverage.MODES:
            r = g[a]
            if (bool(r["first_move"]) != (r["physical"] != g["spinhold"]["physical"])
                    or a == "pair" and bool(r["vs_age"]) != (r["physical"] != g["age"]["physical"])
                    or r["first_request"] and int(r["first_request"]) < 25 * int(r["switch"])):
                raise ValueError("unexplained physical difference")
    check_slots(out, groups, turns)
    return groups


def losses(rows):
    misses = [r for r in rows if not int(r["confirmed"]) and r["arm"] != "still"]
    repeated = [r for r in misses if int(r["frame_pair"]) and not int(r["raw_pair"]) and int(r["copied_misses"])]
    reasons = (*sight.STAGES, "association")
    counts = {"no_" + k: sum(r["reason"] == k for r in misses) for k in reasons}
    if sum(counts.values()) != len(misses):
        raise ValueError("unaccounted loss of a pair")
    return dict(unconfirmed=len(misses), blank=sum(not int(r["usable"]) for r in misses),
                repeated=len(repeated), **counts)


def report(directory, source, out, pilot):
    base.calibrated(directory)
    from robot import delivery_report, view_coverage
    from robot.mat_replay import write

    seeds = base.COPY_PILOT if pilot else base.COPY_SEEDS
    groups = collect(source, out, seeds)
    arms = (*grid.ARMS, *view_coverage.MODES)
    tables = defaultdict(list)
    n = len(grid.CELLS)
    weights = np.random.default_rng(457).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    for watch, delay, disc in product(base.client.WATCHES, command_feedback.DELAYS, ("all", *grid.DISCS)):
        info = dict(layout=watch, delays=delay, disc=disc)
        batch = [groups[s, watch, delay] for s in seeds if disc in ("all", grid.CELLS[base.cell(s)][0])]
        for arm in arms:
            rows = [g[arm] for g in batch]
            total = phase_report.totals(rows)
            for k in ("switch", "first_request", "first_move", "vs_age"):
                total[k] = sum(bool(r[k]) for r in rows)
            tables["summary"].append(dict(**info, arm=arm, **total, **losses(rows)))
        for a, b in [(a, "pair") for a in arms[:-1]] + [("spinhold", "pause"), ("spinhold", "age")]:
            pair = dict(**info, base=a, arm=b)
            changes = delivery_report.transitions(batch, b, a)
            for key in ("confirmed", "frame_pair", "raw_pair"):
                changes["gained_" + key] = sum(int(g[b][key]) > int(g[a][key]) for g in batch)
                changes["lost_" + key] = sum(int(g[b][key]) < int(g[a][key]) for g in batch)
            changes["changed"] = sum(g[b]["physical"] != g[a]["physical"] for g in batch)
            tables["transitions"].append(dict(**pair, **changes))
            if disc == "all" and not pilot:
                intervals = phase_report.intervals(batch, a, b, weights, extra=("confirmed", "frame_pair", "raw_pair"))
                tables["intervals"].extend(dict(**pair, **r) for r in intervals)
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    print(len(groups), "paired groups,", len(arms) * len(groups), "motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.source, args.out, args.pilot)
