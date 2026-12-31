"""Exp419. Score frozen mixtures and the opportunity left in each reachable set."""
import argparse
from pathlib import Path

from robot import blank_turn_report as prior, clearance_report, family_report, frozen_sweep_report
from robot import leg_trial, midpost_report, mixture_choices, route_support_online, route_support_report
from robot import shadow_choices, twin_report


def collect(directory, runs):
    from robot import route_mixture

    return route_support_report.approaches(directory, runs, route_mixture.METHODS)


def exercise(directory, centre, runs):
    from robot import return_walk, route_mixture

    models = shadow_choices.experts(directory.parent)
    names = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in names.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "blend", base="distinct"):
        row = choices[key]
        scan = route_mixture.Scan(return_walk.SPEEDS, True, models)
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[names[key]][0][key], models, "blend", scan=scan)
        if scan.choice != row["blend"] or scan.weight != row["weight"] or any(
                row[k] != v for k, v in scan.evidence.items()):
            raise ValueError("different online evidence, weight or action")
        print(names[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), weight=scan.weight,
                   arm=scan.choice, distinct=row["distinct"], digest=digest)


def check_bounds(path, bounds):
    from robot import guard_report

    old = {(r["condition"], r["room"], r["search"]): r for r in guard_report.read(path) if r["rule"] == "distinct"}
    for r in bounds:
        if r["contacts"] == "all":
            past = old.pop((r["condition"], r["room"], r["search"]))
            for k, p in (("n", "n"), ("departures", "departure"), ("two_floor", "floor"), ("two_ceiling", "ceiling"),
                         ("distinct_touch", "touch"), ("distinct_clean", "clean")):
                if r[k] != int(past[p]):
                    raise ValueError("changed two-expert bound or result")
    if old:
        raise ValueError("missing room or search")


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot import mat_shadow, mixture_sets, route_mixture
    from robot.mat_replay import write

    root = directory.parent
    runs = mixture_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    records = list(mixture_sets.records(runs, rooms, originals, sets, transfer))
    bounds = list(mixture_sets.bounds(records))
    check_bounds(root / "exp418/decisions.tsv", bounds)
    write(out / "menus.tsv", records)
    write(out / "bounds.tsv", bounds)
    write(out / "pairs.tsv", list(mixture_sets.pairs(records, runs)))
    methods = route_mixture.METHODS
    old = (*prior.BASES, *methods)
    arms = (*old, "reveal", *("reveal-" + m for m in methods))
    four, eight = route_support_report.across(rooms, arms)
    pooled = {(c, "pooled"): batch + sets[c, "centre"] for (c, room), batch in sets.items() if room == "gate"}
    for name, data, metrics in (("summary", sets, prior.METRICS), ("pooled", pooled, prior.METRICS),
                                ("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",)),
                                ("transfer", transfer, frozen_sweep_report.METRICS)):
        active = old if name == "transfer" else arms
        excluded = set(mat_shadow.RULES) - {"distinct"}
        if name != "transfer":
            excluded |= {"reveal-" + a for a in excluded}
        shared = [a for a in active if a.removeprefix("reveal-") not in route_mixture.RULES]
        midpost_report.check_prior(root / f"exp418/{name}.tsv", data, metrics, shared, ignore=excluded)
        contrasts = [(a, b) for a, choices in (("blend", old), ("reveal-blend", arms))
                     if a in active for b in choices if a != b]
        twin_report.summarize(out, name, data, metrics, arms=active, seed=419, contrasts=contrasts,
                              show=("distinct", "blend", "reveal-blend"))
        if name in ("summary", "pooled", "transfer"):
            write(out / f"{name}-changes.tsv", list(clearance_report.changes(data, contrasts)))
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Blend decisions on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
