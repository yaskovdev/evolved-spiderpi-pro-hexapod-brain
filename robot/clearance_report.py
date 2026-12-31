"""Exp416. Reproduce every locked score, then open the outcomes and evaluation post surveys."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import blank_turn_report as prior, clearance_choices, clearance_fit, clearance_scores, decoy_report
from robot import family_report, frozen_sweep_report, leg_trial, midpost_report, route_support_online
from robot import route_support_report, swept_report, twin_report

METHODS = ("history", "line", *clearance_fit.METHODS)
OLD = (*prior.BASES, *METHODS)
ARMS = (*OLD, "reveal", *("reveal-" + name for name in METHODS))
CONTRASTS = [(a, b) for a, arms in (("bands", OLD), ("reveal-bands", ARMS)) for b in arms if a != b]


def collect(directory, runs):
    root = directory.parent
    rooms, originals, sets, transfer = route_support_report.approaches(directory, runs, METHODS)
    four, eight = route_support_report.across(rooms, ARMS)
    old = (*prior.BASES, "history", "line")
    other = {"follow", "parts"}
    midpost_report.check_prior(root / "exp415/summary.tsv", sets, prior.METRICS,
                               (*old, "reveal", "reveal-history", "reveal-line"),
                               ignore=other | {"reveal-follow", "reveal-parts"})
    midpost_report.check_prior(root / "exp415/transfer.tsv", transfer, frozen_sweep_report.METRICS, old, ignore=other)
    for name, data, metrics in (("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",))):
        swept_report.check_prior(root, name, data, metrics, (*prior.BASES, "history", "reveal", "reveal-history"))
    return rooms, originals, sets, transfer, four, eight


def changes(sets, contrasts):
    for (condition, room), cases in sets.items():
        for arm, base in contrasts:
            counts = defaultdict(int)
            for g in cases:
                a, b = g[base], g[arm]
                decoy_report.transitions(counts, a, b)
                counts["different"] += a["arm"] != b["arm"]
                delta = float(b["contact_s"]) - float(a["contact_s"])
                counts["added_contact_s"] += max(0., delta)
                counts["lost_contact_s"] += max(0., -delta)
            yield dict(condition=condition, room=room, n=len(cases), arm=arm, base=base, **counts)


def exercise(directory, out, centre, runs):
    from robot import return_walk, route_support

    model = clearance_fit.predictors(out)["bands"]
    examples = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[name][1][k] for k, name in examples.items() if k in runs[name][1]}
    for key in family_report.repeat_keys(choices, "bands", base="outcome"):
        histories, _, scores, positive = runs[examples[key]]
        scan = route_support.Scan(return_walk.SPEEDS, True, model)
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         histories[key], model, "bands", scan=scan)
        values, gaps = model.forecast(scan.inputs)
        np.testing.assert_array_equal(values, scores[key][clearance_fit.METHODS.index("bands")])
        np.testing.assert_array_equal(gaps, positive[key][0])
        if scan.choice != choices[key]["bands"]:
            raise ValueError("different online selection")
        print(examples[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   outcome=choices[key]["outcome"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    runs = clearance_choices.replay(directory.parent, out, verify=True)
    rooms, originals, sets, transfer, four, eight = collect(directory, runs)
    records = list(clearance_scores.records(directory.parent, runs, sets, originals, transfer))
    write(out / "menus.tsv", records)
    write(out / "forecasts.tsv", list(clearance_scores.summarize(records)))
    for name, data, metrics in (("summary", sets, prior.METRICS), ("transfer", transfer, frozen_sweep_report.METRICS),
                                ("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",))):
        arms = OLD if name == "transfer" else ARMS
        contrasts = [(a, b) for a, b in CONTRASTS if a in arms]
        twin_report.summarize(out, name, data, metrics, arms=arms, seed=416, contrasts=contrasts,
                              show=("reveal-bands",))
        if name in ("summary", "transfer"):
            write(out / f"{name}-changes.tsv", list(changes(data, contrasts)))
    if online:
        write(out / "online.tsv", list(exercise(directory, out, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Bands choices on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
