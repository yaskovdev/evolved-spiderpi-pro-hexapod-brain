"""Exp433. Compare the locked choices and the other position's choice on this walk's menu."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import blank_turn_report as prior, flank_report, matched_detours as model, matched_detours_lock as lock
from robot import paired_question_report, post_ambiguity_report, view_route_fixed, view_route_trial as trial
from robot import width_pair_report
from robot.mat_replay import write

ARMS = (*post_ambiguity_report.ARMS, *model.METHODS)
CONTRASTS = [("matched", a) for a in ARMS if a != "matched"]
METRICS = ("touch", "hit", "clean", "any_load", "any_clean", "contact_s")


def execute(case, route):
    ref = case["retry"]
    if not route:
        if ref["departure"]:
            raise ValueError("missing approach")
        return ref
    if not ref["departure"] or route not in lock.ROUTES:
        raise ValueError("unavailable approach")
    row = case["menus"][ref["schedule"]][route]
    if any(row[k] != ref[k] for k in ("inputs", "departure", "tick", "schedule", "goal")):
        raise ValueError("different prefix")
    return row


def selected(starts, fixed):
    cases, records = {}, []
    for key, g in starts.items():
        room, layout, seed = key
        case = cases[key] = {k: g[k] for k in post_ambiguity_report.ARMS}
        for name in model.METHODS:
            route = fixed[key][name]
            row = case[name] = execute(g, route)
            records.append(dict(room=room, layout=layout, seed=seed, arm=name, route=route, digest=row["digest"],
                                **{k: row[k] for k in METRICS}))
    return cases, records


def groups(cases):
    starts, pairs, fours = (defaultdict(list) for _ in range(3))
    details = []
    for seed, room, stream, (left, right) in view_route_fixed.pairs(cases):
        pair = {}
        for a in ARMS:
            first, second = left[a], right[a]
            row = pair[a] = flank_report.together(first, second)
            if a in model.METHODS:
                both = bool(first["departure"] and second["departure"])
                row.update(both=int(both), split=int(both and first["arm"] != second["arm"]))
            details.append(dict(room=room, stream=stream, arm=a, both=None, split=None) | row)
        for cell in ((stream, room), ("all", "all")):
            starts[cell].extend((left, right))
            pairs[cell].append(pair)
    for seed, stream in product(trial.SEEDS, trial.gate.STREAMS):
        batch = [cases[room, f"{side}-{stream}", seed] for room, side in product(trial.ROOMS, trial.FLANKS)]
        four = {a: dict(seed=seed, four_clean=int(all(int(g[a]["clean"]) for g in batch)),
                        any_touch=int(any(int(g[a]["touch"]) for g in batch))) for a in ARMS}
        for s in (stream, "all"):
            fours[s, "four"].append(four)
    return starts, pairs, fours, details


def comparisons(starts, fixed, scores, walks):
    carried, differences = [], []
    for gate, prediction in scores.items():
        room, layout, seed = gate
        centre = "centre", layout, seed
        if room != "gate" or centre not in scores:
            continue
        stream = layout.split("-")[1]
        target = np.subtract(lock.target(gate, walks), lock.target(centre, walks), dtype=float)
        error = prediction - scores[centre] - target
        for i, arm in enumerate(model.METHODS):
            differences.append(dict(seed=seed, layout=layout, stream=stream, arm=arm,
                                    changed=int(np.count_nonzero(target)), mse=np.mean(error[i] ** 2)))
            for own, other in ((gate, centre), (centre, gate)):
                a, b = fixed[own][arm], fixed[other][arm]
                row, base = execute(starts[own], a), execute(starts[own], b)
                carried.append(dict(seed=seed, layout=layout, stream=stream, room=own[0], arm=arm,
                                    own=a, carried=b, different=int(a != b), digest=row["digest"],
                                    other_digest=base["digest"], **{k: row[k] for k in METRICS},
                                    **{"carried_" + k: base[k] for k in METRICS}))
    return carried, differences


def carry_effects(carried, weights):
    table = defaultdict(list)
    for row in carried:
        table[row["arm"], row["room"], row["stream"]].append(row)
    for (arm, room, stream), rows in table.items():
        delta = np.zeros((len(trial.SEEDS), len(METRICS)))
        values = np.array([[float(r[k]) for k in METRICS] for r in rows])
        base = np.array([[float(r["carried_" + k]) for k in METRICS] for r in rows])
        np.add.at(delta, [trial.SEEDS.index(r["seed"]) for r in rows], values - base)
        lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
        for j, metric in enumerate(METRICS):
            yield dict(arm=arm, room=room, stream=stream, metric=metric, n=len(rows),
                       switches=sum(r["different"] for r in rows), own=values[:, j].sum(), carried=base[:, j].sum(),
                       added=sum(values[:, j] > base[:, j]), lost=sum(values[:, j] < base[:, j]),
                       net=delta[:, j].sum(), low=lo[j], high=hi[j])


def errors(differences, weights):
    for stream in (*trial.gate.STREAMS, "all"):
        totals = np.zeros((len(trial.SEEDS), len(model.METHODS)))
        count = np.zeros_like(totals)
        for r in differences:
            if stream in ("all", r["stream"]):
                i = trial.SEEDS.index(r["seed"]), model.METHODS.index(r["arm"])
                totals[i] += r["mse"]
                count[i] += 1
        means = totals.sum(axis=0) / count.sum(axis=0)
        sample = (weights @ totals) / (weights @ count)
        j = model.METHODS.index("matched")
        lo, hi = np.percentile(sample[:, [j]] - sample, [2.5, 97.5], axis=0)
        for i, arm in enumerate(model.METHODS):
            yield dict(stream=stream, arm=arm, n=int(count[:, i].sum()), mse=means[i],
                       matched_minus_arm=means[j] - means[i], low=lo[i], high=hi[i])


def report(archive, survey, frozen, out):
    starts, fixed, scores, walks = lock.locked(archive, survey, frozen)
    cases, records = selected(starts, fixed)
    singles, pairs, fours, details = groups(cases)
    carried, differences = comparisons(starts, fixed, scores, walks)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "executions.tsv", records)
    write(out / "pairs.tsv", details)
    write(out / "changes.tsv", [dict(stream=s, room=r, base=b,
                                     **paired_question_report.changes(batch, pairs[s, r], b, "matched"))
                                for (s, r), batch in singles.items() for _, b in CONTRASTS])
    write(out / "four-draws.tsv", [dict(stream=s, arm=a, **g[a]) for (s, _), batch in fours.items()
                                   if s != "all" for g in batch for a in ARMS])
    for name, data, metrics in (("summary", singles, prior.METRICS), ("paired", pairs, flank_report.PAIRED),
                                ("fours", fours, ("four_clean", "any_touch"))):
        write(out / f"{name}.tsv", list(flank_report.totals(data, metrics, arms=ARMS)))
        intervals = width_pair_report.intervals(data, seed=433, contrasts=CONTRASTS, metrics=metrics)
        write(out / f"{name}-intervals.tsv", list(intervals))
    n = len(trial.SEEDS)
    weights = np.random.default_rng(433).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    write(out / "carried.tsv", carried)
    write(out / "effects.tsv", list(carry_effects(carried, weights)))
    write(out / "differences.tsv", differences)
    write(out / "errors.tsv", list(errors(differences, weights)))
    print(len(cases), "starts per policy,", len(ARMS), "policies,", len(differences) // len(model.METHODS),
          "comparable Gate/Centre departures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.archive, args.survey, args.frozen, args.out)
