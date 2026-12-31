"""Exp390. Seal the choices from prefixes, then compare the actual walks and reflected pairs."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import clutter_fit, clutter_gate as trial, flank_report, frozen_sweep_report, leg_trial
from robot import rank_choices, rank_report, rank_trial

CONTRASTS = tuple((a, b) for a in trial.METHODS for b in trial.ARMS if a != b)


def choices(directory, source, out, name, *, verify, models=None, sides=False):
    from robot import guard_report, post_pair_report, rank_routes, region_report
    from robot.mat_replay import write

    if models is None:
        models = clutter_fit.predictors(directory.parent)
    methods = tuple(models)
    histories = post_pair_report.load(source / "histories.npz")
    rows, x, scores = rank_choices.choose(histories, models, methods=methods, sides=sides)
    table, data = out / f"{name}-choices.tsv", out / f"{name}-scores.npz"
    fields = dict(keys=list(histories), inputs=x, scores=scores, methods=methods,
                  menu=rank_routes.MENU, targets=rank_routes.TARGETS)
    if not verify:
        write(table, rows)
        np.savez_compressed(data, **fields)
    else:
        for row, saved in zip(rows, guard_report.read(table), strict=True):
            if {k: str(v) for k, v in row.items()} != saved:
                raise ValueError("different replayed choice")
        with np.load(data) as z:
            for k, v in fields.items():
                np.testing.assert_array_equal(z[k], v, err_msg=k)
    return histories, {region_report.key(r): r for r in rows}


def assign(groups, decisions, online):
    if online:
        for key, g in groups.items():
            ref = g["spinhold"]
            for m in trial.METHODS:
                if ref[m] != (decisions[key][m] if key in decisions else ""):
                    raise ValueError(f"different online choice: {key} {m}")
    rank_report.assign(groups, decisions, methods=trial.METHODS)


def summarize(out, name, sets, metrics):
    from robot import width_pair_report
    from robot.mat_replay import write

    totals = list(flank_report.totals(sets, metrics, arms=trial.ARMS))
    intervals = width_pair_report.intervals(sets, seed=390, contrasts=CONTRASTS, metrics=metrics)
    write(out / f"{name}.tsv", totals)
    write(out / f"{name}-intervals.tsv", list(intervals))
    for r in totals:
        if r["layout"] in ("busy", "all", "paired") and r["arm"] in ("spinhold", *trial.METHODS):
            print(r["condition"], r["layout"], r["arm"], *(int(r[k]) for k in metrics[:5]))


def gates(out, pilot, histories, decisions):
    from robot.mat_replay import write

    groups = trial.index(out, pilot)
    frozen_sweep_report.join(out, groups, extras=())
    assign(groups, decisions, True)
    _, sets, paired, details = flank_report.paired_sets(groups, histories, trial.ARMS, trial.METHODS, trial.selected)
    flows = []
    for (condition, layout), batch in sets.items():
        for arm, base in CONTRASTS:
            counts = flank_report.flows(batch, arm, base)
            choices = [g[arm]["arm"] for g in batch]
            flows.append(dict(condition=condition, layout=layout, n=len(batch), arm=arm, base=base, **counts,
                              departed=sum(bool(g["spinhold"]["bend"]) for g in batch),
                              wide=sum(a.startswith("wide") for a in choices),
                              either84=sum(a in trial.gate.WIDE for a in choices)))
    write(out / "flows.tsv", flows)
    write(out / "pairs.tsv", details)
    summarize(out, "summary", sets, flank_report.METRICS)
    summarize(out, "joint", paired, flank_report.PAIRED)


def transfer(source, out, decisions):
    groups = rank_trial.index(source, "test")
    frozen_sweep_report.join(source, groups, extras=trial.gate.WIDE)
    assign(groups, decisions, False)
    sets = defaultdict(list)
    for (condition, layout, _), group in groups.items():
        for shape in ("all", layout.split("-")[-1]):
            sets[condition.split("-")[-1], shape].append(group)
    summarize(out, "transfer", sets, frozen_sweep_report.METRICS)


def main(directory, out, old, pilot, replay):
    leg_trial.controller(directory)
    for name, source in (("gate", out), ("transfer", old)):
        if source is None:
            continue
        histories, decisions = choices(directory, source, out, name, verify=not replay)
        print(name, len(histories), "departures", flush=True)
        if not replay:
            if name == "gate":
                gates(out, pilot, histories, decisions)
            else:
                transfer(old, out, decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside the frozen exp390 models")
    parser.add_argument("out", type=Path)
    parser.add_argument("--old", type=Path, help="exp360/test ledgers and histories")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replay", action="store_true", help="use only the observations and frozen models")
    args = parser.parse_args()
    main(args.directory, args.out, args.old, args.pilot, args.replay)
