"""Exp378. Count all starts, including those where the brake never interrupted the drive."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import early_trial, frozen_sweep_report, leg_trial, rank_report, rank_trial, release_trial

METRICS = rank_report.METRICS


def collect(directory, out, pilot, audit, workers):
    leg_trial.controller(directory)
    from robot import echo_release, release_audit, speed_loop_report

    train = directory.parent / "exp360/train"
    groups = rank_trial.index(train, "train")
    frozen_sweep_report.join(train, groups, extras=())
    records = speed_loop_report.indexed(out / "returns.tsv")
    changed = {}
    for key, g in groups.items():
        r = g["spinhold"]
        if r["stop"] != "near" or (pilot and key[-1] not in release_trial.PILOT):
            continue
        batch = {arm: records.pop((*key, arm)) for arm in ("spinhold", *echo_release.RULES)}
        if any(batch["spinhold"][k] != v for k, v in r.items() if k in batch["spinhold"]):
            raise ValueError("changed spinhold replay")
        changed[key] = batch
    if records:
        raise ValueError("unmatched intervention")
    if audit:
        release_audit.audit(directory, out, changed, workers)
    frozen_sweep_report.join(out, changed, extras=())
    if pilot:
        groups = {k: groups[k] for k in changed}
    for key, g in groups.items():
        for arm in echo_release.RULES:
            g[arm] = changed[key][arm] if key in changed else g["spinhold"]
    return groups, changed


def thin(batch, w):
    """Expected Last outcomes at Twice's acceptance rate among Last releases in this mode."""
    waited = rank_report.totals(batch, "wait")
    last = np.array([int(g["last"].get("released", 0)) for g in batch])
    twice = np.array([int(g["twice"].get("released", 0)) for g in batch])
    if np.any(twice > last):
        raise ValueError("Twice is not a subset of Last")
    rate = (w @ twice) / np.maximum(1, w @ last)
    return w @ waited + rate[:, None] * (w @ (rank_report.totals(batch, "last") - waited))


def samples(sets, arms):
    rng = np.random.default_rng(378)
    totals = {}
    for mode, batch in sets.items():
        n = len(batch)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        w = np.vstack((np.ones(n), weights))
        block = {a: w @ rank_report.totals(batch, a) for a in arms}
        block["thin"] = thin(batch, w)
        totals[mode] = block
    if "both" in totals and "mixed" in totals:
        totals["both+mixed"] = {a: x + totals["mixed"][a] for a, x in totals["both"].items()}
    return totals


def changes(mode, batch, method):
    rows = [g[method] for g in batch]
    before = [g["spinhold"] for g in batch]
    flow = dict(mode=mode, arm=method, stops=len(rows), released=sum(int(r["released"]) for r in rows))
    for stage in ("before", "wait", "resumed", "lower", "none"):
        flow[stage] = sum(r["audit"]["phase"] == stage for r in rows)
    for field, target in (("contact", "touch"), ("load", "any_load"), ("clean_load", "any_clean")):
        delta = [int(r[target]) - int(b[target]) for r, b in zip(rows, before, strict=True)]
        flow["added_" + field] = delta.count(1)
        flow["lost_" + field] = delta.count(-1)
    flow["new_clean"] = sum(int(r["clean"]) and not b["any_load"] for r, b in zip(rows, before, strict=True))
    flow["was_loaded"] = sum(int(r["clean"]) and b["any_load"] for r, b in zip(rows, before, strict=True))
    return flow


def report(directory, out, pilot, audit, workers):
    groups, changed = collect(directory, out, pilot, audit, workers)
    from robot import echo_release
    from robot.mat_replay import write

    arms = (*early_trial.prior.CONTROLS, *echo_release.RULES)
    sets = defaultdict(list)
    for (condition, _, _), g in groups.items():
        sets[condition.split("-")[-1]].append(g)
    results = samples(sets, arms)
    sets["both+mixed"] = sets["both"] + sets["mixed"]
    summary, intervals, flows = [], [], []
    for mode, scores in results.items():
        batch = sets[mode]
        info = dict(mode=mode, n=len(batch))
        for a, x in scores.items():
            row = dict(**info, arm=a, **dict(zip(METRICS, x[0], strict=True)))
            summary.append(row)
            if mode == "both+mixed":
                print(a, *np.round(x[0], 3))
            if a == "twice":
                continue
            diff = scores["twice"] - x
            lo, hi = np.percentile(diff[1:], [2.5, 97.5], axis=0)
            for i, m in enumerate(METRICS):
                intervals.append(dict(**info, base=a, arm="twice", metric=m, net=diff[0, i], low=lo[i], high=hi[i]))
        stopped = [g for (c, _, _), g in changed.items() if c.split("-")[-1] in mode.split("+")]
        for method in ("spinhold", *echo_release.RULES):
            flows.append(changes(mode, stopped, method))
    write(out / "summary.tsv", summary)
    write(out / "intervals.tsv", intervals)
    write(out / "flows.tsv", flows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot, args.audit, args.workers)
