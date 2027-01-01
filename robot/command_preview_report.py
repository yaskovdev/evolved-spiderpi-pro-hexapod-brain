"""Exp452. Compare held-out forecast errors and actual six-leg returns at both deadlines."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import approach_deadline_report as clocks, body_query_report, command_preview as study
from robot import command_preview_fit, flank_hypotheses_report, flank_report, leg_trial, swept_count_report as prior

REFERENCE = "3b71895fee7282e1b69461d5c1b21ddd8ccce68d26935ebd41df2179bcc850d3"
SELECTED = ("retry", "peak", "bothsides", *study.METHODS)
ERRORS = ("contact", "hit", "clean", "load")
EXTRA = (("remember", "preview"), ("past", "static"))


def errors(rows, forecasts, labels):
    if labels.keys() != forecasts.keys():
        raise ValueError("different forecast and outcome menus")
    groups = defaultdict(list)
    for key, (predicted, _) in forecasts.items():
        schedule, stamp, truth = labels[key]
        if (schedule, stamp) != (rows[key]["schedule"], rows[key]["inputs"]) or predicted.shape[1:] != truth.shape:
            raise ValueError("different search history or incomplete menu")
        room, layout, seed = key
        row = dict(room=room, layout=layout, seed=seed)
        # Complementing both the clear label and the probability leaves the contact Brier error unchanged.
        for method, scores in zip(study.METHODS, predicted, strict=True):
            for metric, error in zip(ERRORS, np.square(scores - truth).mean(axis=0), strict=True):
                row[f"{metric}_{method}"] = error
        stream = layout.split("-")[1]
        motion = "turn" if schedule == "turn" else "step"
        for scope in ((stream, room), (stream, "all"), ("all", "all"), (motion, "all")):
            groups[scope].append(row)
    prior.by_room(groups)
    return groups


def last_move(commands):
    from robot import return_body

    ticks = np.flatnonzero(np.any(commands[:, 1:] != 0., axis=1))
    if not len(ticks):
        return "turn", None
    age = (len(commands) - 1 - ticks[-1]) / return_body.HZ
    return ("recent" if age < study.SECONDS else "earlier"), age


def history_groups(data, rows, starts):
    from robot import early_branch_report, path_maps_lock, view_route_trial

    indexed = {early_branch_report.identity(g["retry"]): g for g in starts}
    groups, records = defaultdict(list), []
    for key, schedule, h in path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip"):
        row = rows[key]
        if row["schedule"] != schedule or row["inputs"] != ("" if h is None else view_route_trial.fingerprint(h)):
            raise ValueError("different search history")
        if h is None:
            continue
        group, age = last_move(h[-1])
        if (group == "turn") != (schedule == "turn"):
            raise ValueError("search step did not reach the gait")
        groups[group, "all"].append(indexed[key])
        records.append(dict(room=key[0], layout=key[1], seed=key[2], group=group, last_move_age=age))
    return groups, records


def report(data, lock, expected, out):
    from robot.mat_replay import write

    rows, scores = prior.locked(lock, expected, 452, study.METHODS, study.choose)
    menus = errors(rows, scores, command_preview_fit.targets(data))
    results = prior.outcomes(data, rows, study.METHODS, 451, REFERENCE, prior.DEADLINES, room_totals=True)
    groups, _, arms = results
    labels = [clocks.label(c, a) for c in prior.DEADLINES for a in arms]
    sides, pairs = flank_hypotheses_report.matched(groups, rows, labels)
    pairs["all", "all"] = pairs["identical", "all"] + pairs["different", "all"]
    paired = (*flank_hypotheses_report.PAIRED, "neither_clean")
    measures = [(metric, study.METHODS) for metric in ERRORS]
    comparisons = prior.tables(out, rows, menus, results, primary="preview", measures=measures, selected=SELECTED,
                               seed=452, extra=EXTRA)
    for name, sets, metrics in (("sides", sides, clocks.METRICS), ("joint", pairs, paired)):
        write(out / f"{name}.tsv", list(flank_report.totals(sets, metrics, arms=labels)))
        ci = body_query_report.intervals(sets, comparisons, seed=452, metrics=metrics)
        write(out / f"{name}_intervals.tsv", list(ci))
    history, records = history_groups(data, rows, groups["all", "all"])
    memory = [(clocks.label(c, a), clocks.label(c, b)) for c in prior.DEADLINES for a, b in EXTRA]
    write(out / "history.tsv", records)
    write(out / "memory.tsv", list(flank_report.totals(history, clocks.METRICS, arms=labels)))
    ci = body_query_report.intervals(history, memory, seed=452, metrics=clocks.METRICS)
    write(out / "memory_intervals.tsv", list(ci))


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
