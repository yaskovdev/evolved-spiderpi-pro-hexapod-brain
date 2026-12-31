"""Exp389. Score only the chosen whole walks. Keep missed and unreached offers in the denominator."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import decoy_report, early_trial, frozen_sweep_report, leg_trial, turn_data, turn_replay


def checked(source, out):
    from robot import guard_report

    rows, x, scores = turn_replay.choices(source, out, turn_replay.predictors(out))
    saved = guard_report.read(out / "choices.tsv")
    for old, r in zip(saved, rows.values(), strict=True):
        if old != {k: str(v) for k, v in r.items()}:
            raise ValueError("choice not reproducible on the recorded observations")
    with np.load(out / "scores.npz") as data:
        for name, value in dict(keys=list(rows), inputs=x, scores=scores).items():
            np.testing.assert_array_equal(data[name], value, err_msg=name)
    return rows


def collect(groups, rows, events):
    from robot import region_report, turn_choice

    pairs = {region_report.key(r): r for r in events}
    if len(events) != len(pairs):
        raise ValueError("repeated pair")
    sets, offers = defaultdict(list), []
    for key, g in groups.items():
        condition, layout, seed = key
        ref = g["spinhold"]
        event = pairs.pop(key, None)
        plan = rows.pop(key, None)
        selected = dict.fromkeys(("hold", *turn_choice.METHODS), ref)
        info = dict(condition=condition, layout=layout, seed=seed, departed=int(bool(ref["bend"])),
                    paired=int(event is not None), offered=int(plan is not None), before=0, changed=0)
        expected = list(turn_data.pairs(g, "test"))
        if bool(expected) != bool(event) or bool(plan) != bool(event and event["turn"]):
            raise ValueError("incomplete or spurious turn")
        if expected:
            (first, taper, hold, _, tick), = expected
            if (float(event["first"]) != first or event["original"] != "1" or event["turn"] != ref["handoff"]
                    or event["changed"] and (not tick or int(event["changed"]) < tick)):
                raise ValueError("wrong pair or clock")
            if plan:
                if plan["first"] != first or plan["turn"] != tick:
                    raise ValueError("wrong offer")
                before = int(bool(ref["first_s"]) and round(float(ref["first_s"]) * 500) < tick * region_report.STEPS)
                if before != int(event["before"]):
                    raise ValueError("wrong pre-turn contact")
                info.update(before=before, changed=int(bool(event["changed"])))
                selected["hold"] = g[hold]
                for m in turn_choice.METHODS:
                    if plan[m] not in (taper, hold):
                        raise ValueError("changed the first bend")
                    selected[m] = g[plan[m]]
        g.update(selected)
        g["offer"] = info
        offers.append(info)
        for shape in ("all", layout.split("-")[-1]):
            sets[condition.split("-")[-1], shape].append(g)
    if rows or pairs:
        raise ValueError("unmatched choices")
    return sets, offers


def opportunity(batch):
    counts = defaultdict(int)
    for g in batch:
        ref, other, event = g["spinhold"], g["hold"], g["offer"]
        for name in ("departed", "paired", "offered", "before", "changed"):
            counts[name] += event[name]
        counts["offered_touch"] += event["offered"] * int(ref["touch"])
        counts["avoidable"] += int(ref["touch"]) > int(other["touch"])
        counts["rescuable"] += int(ref["touch"]) * int(other["clean"])
        for metric in ("hit", "clean", "any_load"):
            counts["possible_" + metric] += int(other[metric]) > int(ref[metric])
    return counts


def report(directory, source, out):
    leg_trial.controller(directory)
    from robot import guard_report, turn_choice, width_pair_report
    from robot.mat_replay import write

    rows = checked(source, out)
    groups, _ = turn_data.index(source, "test")
    sets, offers = collect(groups, rows, guard_report.read(out / "test-pairs.tsv"))
    methods = ("hold", *turn_choice.METHODS)
    arms = (*early_trial.prior.CONTROLS, *methods)
    metrics = frozen_sweep_report.METRICS
    summary, options, flows = [], [], []
    for (mode, shape), batch in sets.items():
        key = dict(condition=mode, layout=shape, n=len(batch))
        options.append(dict(**key, **opportunity(batch)))
        for a in arms:
            totals = {k: sum(float(g[a][k]) for g in batch) for k in metrics}
            summary.append(dict(**key, arm=a, **totals))
            if a in methods:
                moves = defaultdict(int)
                for g in batch:
                    decoy_report.transitions(moves, g["spinhold"], g[a])
                    chose = g[a]["arm"].startswith("hold")
                    moves["chose_hold"] += chose
                    moves["changed"] += chose * g["offer"]["changed"]
                flows.append(dict(**key, arm=a, **moves))
            if shape == "all":
                print(mode, a, *(int(totals[k]) for k in metrics[:-1]), round(totals["contact_s"], 2))
    contrasts = [(a, b) for a, b in product(methods, arms) if a != b]
    intervals = width_pair_report.intervals(sets, seed=389, contrasts=contrasts, metrics=metrics)
    for name, data in (("summary", summary), ("options", options), ("offers", offers), ("flows", flows),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="exp360/test")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.source, args.out)
