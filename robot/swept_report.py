"""Exp415. Score the frozen choices. The post survey only enters the ranking diagnostic."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report as prior, family_report, frozen_sweep_report, leg_trial
from robot import midpost_report, route_support_report as previous, swept_choices, swept_pairs
from robot import twin_report


def check_prior(root, name, sets, metrics, arms):
    prior_arms = previous.OLD if name == "transfer" else previous.ARMS
    midpost_report.check_prior(root / f"exp414/{name}.tsv", sets, metrics, arms, ignore=set(prior_arms) - set(arms))


def collect(directory, runs):
    from robot import swept_clearance

    root = directory.parent
    methods = ("history", *swept_clearance.METHODS)
    rooms, originals, sets, transfer = previous.approaches(directory, runs, methods)
    old = (*prior.BASES, "history")
    check_prior(root, "summary", sets, prior.METRICS, (*old, "reveal", "reveal-history"))
    check_prior(root, "transfer", transfer, frozen_sweep_report.METRICS, old)
    return rooms, originals, sets, transfer


def menus(sets, originals):
    from robot import early_routes, region_report

    for (condition, room), batch in sets.items():
        for g in batch:
            key = region_report.key(g["choice"])
            for search in ("spinhold", "reveal"):
                step = search == "reveal" and bool(g["choice"]["reveal"])
                source = room + "-step" if step else room
                menu = g if step else originals[room][key]
                active = bool(g[search]["bend"])
                row = dict(condition=condition, room=room, search=search, layout=key[1], seed=key[2],
                           step=int(step), departure=int(active))
                paths = [menu[a] for a in early_routes.PATHS] if active else []
                yield source, key, row, paths


def comparisons(out, runs, sets, originals):
    surveyed = {name: swept_pairs.surveyed(out, name, data[0]) for name, data in runs.items() if name != "old"}
    for source, key, row, paths in menus(sets, originals):
        if bool(paths) != (key in surveyed[source]):
            raise ValueError("unknown departure")
        yield swept_pairs.compare(row, paths, runs[source][2].get(key), surveyed[source].get(key))


def changes(sets, contrasts):
    for (condition, room), batch in sets.items():
        for a, b in contrasts:
            yield dict(condition=condition, room=room, n=len(batch), arm=a, base=b,
                       different=sum(g[a]["arm"] != g[b]["arm"] for g in batch), **prior.transitions(batch, a, b))


def exercise(directory, runs, centre):
    from robot import envelope_audit, return_walk, route_support_fit, route_support_online, swept_clearance

    root = directory.parent
    model = route_support_fit.predictors(root, root / "exp414")["history"]
    boxes = envelope_audit.calibration(root / "exp352/calibration.npz")
    decisions, examples = {}, {}
    for key, g in centre.items():
        name = "centre-step" if g["choice"]["reveal"] else "centre"
        if key in runs[name][1]:
            decisions[key] = runs[name][1][key]
            examples[key] = name
    for key in family_report.repeat_keys(decisions, "parts", base="history"):
        name = examples[key]
        scan = swept_clearance.Scan(return_walk.SPEEDS, True, model, boxes, "parts")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[name][0][key], model, "parts", scan=scan)
        np.testing.assert_array_equal(scan.gaps, runs[name][2][key])
        choice = decisions[key]
        if choice["parts"] != scan.choice:
            raise ValueError("online selection differs from the lock")
        print(name, *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   history=choice["history"], digest=digest)


def report(directory, out, *, online=False, ranking=False):
    leg_trial.controller(directory)
    from robot import swept_clearance
    from robot.mat_replay import write

    runs = {k: (h, d, gaps) for k, h, d, gaps in swept_choices.replay(directory.parent, out)}
    rooms, originals, sets, transfer = collect(directory, runs)
    if ranking:
        pairs = list(comparisons(out, runs, sets, originals))
        write(out / "pairs.tsv", pairs)
        write(out / "ranking.tsv", list(swept_pairs.summarize(pairs)))
        return
    methods = ("history", *swept_clearance.METHODS)
    old = (*prior.BASES, *methods)
    arms = (*old, "reveal", *("reveal-" + m for m in methods))
    contrasts = [(a, b) for a, choices in (("parts", old), ("reveal-parts", arms)) for b in choices if a != b]
    write(out / "changes.tsv", list(changes(sets, contrasts)))
    twin_report.summarize(out, "summary", sets, prior.METRICS, arms=arms, seed=415, contrasts=contrasts, show=methods)
    twin_report.summarize(out, "transfer", transfer, frozen_sweep_report.METRICS, arms=old, seed=415,
                          contrasts=[(a, b) for a, b in contrasts if a in old], show=methods)
    if online:
        write(out / "online.tsv", list(exercise(directory, runs, rooms["centre"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--online", action="store_true", help="also replay eight Parts decisions in MuJoCo")
    group.add_argument("--ranking", action="store_true", help="score only the separate post survey diagnostic")
    args = parser.parse_args()
    report(args.directory, args.out, online=args.online, ranking=args.ranking)
