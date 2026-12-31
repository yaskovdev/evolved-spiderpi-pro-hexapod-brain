"""Exp397. Separate hindsight common routes from routes actually taken on both flanks."""
import argparse
from functools import partial
from itertools import product
from operator import getitem
from pathlib import Path

import numpy as np

from robot import early_report, flank_audit, flank_report, flank_trial as gate, frozen_sweep_report, leg_trial
from robot import shared_trial as trial

OLD = ("spinhold", *gate.WIDE)


def verify(directory, archive, out, pilot):
    from robot import early_routes, post_pair_report, rank_choices, rank_fit, rank_report, region_report

    old = gate.index(archive, pilot)
    flank_audit.verify_choices(archive, old)
    frozen_sweep_report.join(archive, old, extras=())
    previous = post_pair_report.load(archive / "histories.npz")
    groups = early_report.index(out, schedule=partial(trial.keys, pilot), draw=gate.draw)
    frozen_sweep_report.join(out, groups, extras=early_routes.PATHS)
    histories = post_pair_report.load(out / "histories.npz")
    if histories.keys() != previous.keys() & groups.keys():
        raise ValueError("missing or additional departure")
    for key, history in histories.items():
        if not post_pair_report.same_inputs(history, previous[key]):
            raise ValueError(f"changed observations or commands: {key}")
    with np.load(directory.parent / "exp360/models.npz") as data:
        models = {"rank": rank_fit.Predictor(data, "rank")}
    rows, features, _ = rank_choices.choose(histories, models, methods=models)
    choices = {region_report.key(r): r for r in rows}
    rank_report.assign(groups, choices, methods=models)
    motions = arrays = 0
    for key, g in groups.items():
        check = g["spinhold"]["audit"]
        if check["old_arms"].split(",") != sorted(old[key]) or len(check["motion_sha256"]) != 64:
            raise ValueError(f"unverified archive: {key}")
        motions += len(old[key])
        arrays += int(check["old_arrays"])
        ref = old[key]["spinhold"]
        if g["rank"]["arm"] != (ref["rank"] or "spinhold"):
            raise ValueError(f"changed Rank decision: {key}")
        for a, r in old[key].items():
            if (any(g[a][k] != v for k, v in r.items() if k not in (*gate.METHODS, "audit"))
                    or any(g[a]["audit"][k] != v for k, v in r["audit"].items())):
                raise ValueError(f"changed score or audit: {key} {a}")
    print(len(histories), "decisions,", motions, "old motions,", arrays, "arrays matched")
    return groups, histories, dict(zip(choices, features, strict=True))


def common(batch, options):
    sets = [{a for a in options if int(g[a]["clean"])} for g in batch]
    labels = set.intersection(*sets)
    return dict(labels=",".join(sorted(labels)), common=int(bool(labels)),
                missing=sum(not s for s in sets), conflict=int(all(sets) and not labels))


def compare(batch, paths):
    old, full, fixed = (common(batch, options) for options in (OLD, ("spinhold", *paths), paths))
    return dict(departures=sum(bool(g["spinhold"]["bend"]) for g in batch),
                old_conflict=old["conflict"], old_common=old["common"], resolved=old["conflict"] * full["common"],
                **full, **{"fixed_" + k: v for k, v in fixed.items()},
                rank=int(all(int(g["rank"]["clean"]) for g in batch)),
                spinhold=int(all(int(g["spinhold"]["clean"]) for g in batch)))


def cases(groups, inputs, paths, seeds):
    pairs, four = [], []
    for mode, seed in product(gate.MODES, seeds):
        rooms = []
        for stream in gate.STREAMS:
            keys = [(f"view-mid-{mode}", f"{room}-{stream}", seed) for room in ("left", "right")]
            batch = [groups[k] for k in keys]
            rooms.extend(batch)
            row = compare(batch, paths)
            layer = "no_pair"
            if row["departures"] == 2:
                layer = "same" if np.array_equal(*(inputs[k] for k in keys)) else "different"
            pairs.append(dict(condition=f"{mode}-{stream}", seed=seed, inputs=layer, **row))
        four.append(dict(condition=mode, seed=seed, **compare(rooms, paths)))
    return pairs, four


def intervals(rows, paths, seeds):
    n = len(seeds)
    weights = np.random.default_rng(397).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    for name in sorted({r["condition"] for r in rows}):
        batch = [r for r in rows if r["condition"] == name]
        if [r["seed"] for r in batch] != list(seeds):
            raise ValueError("need each matched draw exactly once")
        metrics = {k: [r[k] for r in batch] for k in
                   ("old_common", "old_conflict", "resolved", "common", "conflict", "fixed_common",
                    "fixed_conflict", "rank", "spinhold")}
        metrics["not_started"] = [int(not r["departures"]) for r in batch]
        for prefix in ("", "fixed_"):
            metrics[prefix + "missing"] = [int(r[prefix + "missing"] > 0) for r in batch]
        if "inputs" in batch[0]:
            for layer in ("same", "different"):
                for k in ("old_conflict", "resolved", "conflict"):
                    metrics[k + "_" + layer] = [r[k] * (r["inputs"] == layer) for r in batch]
        for a in paths:
            metrics[a] = [int(a in r["fixed_labels"].split(",")) for r in batch]
        # Within each resample compare with the best single offset used everywhere, not one per room.
        counts = np.vstack((np.ones(n), weights)) @ np.array(list(metrics.values())).T
        estimates = dict(zip(metrics, counts.T, strict=True))
        estimates["best_fixed"] = np.maximum.reduce([estimates[a] for a in paths])
        for base in ("rank", "spinhold", "best_fixed"):
            estimates["over_" + base] = estimates["fixed_common"] - estimates[base]
        for metric, v in estimates.items():
            low, high = np.percentile(v[1:], [2.5, 97.5])
            yield dict(condition=name, metric=metric, n=n, count=int(v[0]), low=low, high=high)


def report(directory, archive, out, pilot):
    leg_trial.controller(directory)
    from robot import early_routes, width_pair_report
    from robot.mat_replay import write

    groups, histories, inputs = verify(directory, archive, out, pilot)
    seeds = gate.PILOT if pilot else gate.SEEDS
    paths = tuple(early_routes.PATHS)
    arms = (*gate.early_trial.prior.CONTROLS, *paths, "rank")
    _, sets, _, _ = flank_report.paired_sets(groups, histories, arms, ("rank",), getitem)
    pairs, four = cases(groups, inputs, paths, seeds)
    totals = [r for batch in (pairs, four) for r in intervals(batch, paths, seeds)]
    summary = list(flank_report.totals(sets, flank_report.METRICS, arms=arms))
    changes = width_pair_report.intervals(sets, seed=397, metrics=frozen_sweep_report.METRICS,
                                          contrasts=[(a, "spinhold") for a in arms if a != "spinhold"])
    for name, rows in (("pairs", pairs), ("four", four), ("intervals", totals),
                       ("summary", summary), ("changes", list(changes))):
        write(out / f"{name}.tsv", rows)
    for r in totals:
        if r["metric"] in ("old_conflict", "resolved", "common", "fixed_common", "rank", "spinhold", "best_fixed"):
            print(r["condition"], r["metric"], r["count"], r["low"], r["high"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360")
    parser.add_argument("archive", type=Path, help="exp383 ledgers, choices and histories")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.archive, args.out, args.pilot)
