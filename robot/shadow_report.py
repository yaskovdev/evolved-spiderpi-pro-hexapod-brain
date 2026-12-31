"""Exp418. Score the switches on complete paired walks, including unsuccessful searches."""
import argparse
from pathlib import Path

from robot import blank_turn_report as prior, clearance_report, family_report, flank_report, frozen_sweep_report
from robot import lane_fit, leg_trial, midpost_report, priority_report, route_support_online, route_support_report
from robot import shadow_choices, twin_report


def collect(directory, runs):
    from robot import mat_shadow

    return route_support_report.approaches(directory, runs, (*mat_shadow.EXPERTS, *mat_shadow.RULES))


def exercise(directory, centre, runs):
    from robot import mat_shadow, return_walk

    models = shadow_choices.experts(directory.parent)
    names = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in names.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "loosepair", base="lanepair"):
        row = choices[key]
        scan = mat_shadow.Scan(return_walk.SPEEDS, True, models)
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[names[key]][0][key], models, "distinct", scan=scan)
        if scan.choice != row["distinct"] or any(row[k] != v for k, v in scan.evidence.items()):
            raise ValueError("different online evidence or choice")
        print(names[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   expert=mat_shadow.switches(row)["distinct"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot import mat_shadow, shadow_pairs
    from robot.mat_replay import write

    root = directory.parent
    runs = shadow_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    old = (*prior.BASES, *mat_shadow.EXPERTS, *mat_shadow.RULES)
    arms = (*old, "reveal", *("reveal-" + m for m in old[len(prior.BASES):]))
    four, eight = route_support_report.across(rooms, arms)
    controls = (*prior.BASES, *mat_shadow.EXPERTS)
    midpost_report.check_prior(root / "exp409/summary.tsv", sets, flank_report.METRICS, controls,
                               ignore=set(midpost_report.ARMS) - set(controls))
    midpost_report.check_prior(root / "exp404/transfer.tsv", transfer, frozen_sweep_report.METRICS, controls,
                               ignore=set((*twin_report.BASES, *lane_fit.METHODS)) - set(controls))
    pooled = {(c, "pooled"): batch + sets[c, "centre"] for (c, room), batch in sets.items() if room == "gate"}
    for name, data, metrics in (("summary", sets, prior.METRICS), ("pooled", pooled, prior.METRICS),
                                ("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",)),
                                ("transfer", transfer, frozen_sweep_report.METRICS)):
        methods = old if name == "transfer" else arms
        if name != "pooled":
            past = priority_report.OLD if name == "transfer" else priority_report.ARMS
            shared = [a for a in past if a in methods]
            midpost_report.check_prior(root / f"exp417/{name}.tsv", data, metrics, shared,
                                       ignore=set(past) - set(shared))
        contrasts = [(a, b) for a, choices in (("distinct", old), ("reveal-distinct", arms))
                     if a in methods for b in choices if b != a]
        twin_report.summarize(out, name, data, metrics, arms=methods, seed=418, contrasts=contrasts,
                              show=("distinct", "reveal-distinct"))
        if name in ("summary", "transfer", "pooled"):
            write(out / f"{name}-changes.tsv", list(clearance_report.changes(data, contrasts)))
    rows = list(shadow_pairs.records(runs, rooms, originals, sets, transfer))
    pairs = list(shadow_pairs.paired(rows))
    write(out / "switches.tsv", rows)
    write(out / "decisions.tsv", list(shadow_pairs.decisions(rows)))
    write(out / "pairs.tsv", pairs)
    write(out / "ranks.tsv", list(shadow_pairs.ranks(pairs)))
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Distinct decisions on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
