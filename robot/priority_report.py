"""Exp417. Test contact-first selection and the checks separately on identical approaches."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report as prior, clearance_fit, clearance_report, family_report, frozen_sweep_report
from robot import leg_trial, midpost_report, priority_choices, priority_stages, route_support_online
from robot import route_support_report, twin_report

OLD = (*prior.BASES, *priority_choices.RULES)
ARMS = (*OLD, "reveal", *("reveal-" + m for m in priority_choices.RULES))
PAIRS = (("outcome-risk5", "outcome"), ("bands", "open-clean"), ("risk1", "open-risk1"),
         ("near5", "open-near5"), ("open-risk5", "open-clean"))
CONTRASTS = [(a, b) for a, arms in (("risk5", OLD), ("reveal-risk5", ARMS)) for b in arms if a != b]
CONTRASTS.extend((p + a, p + b) for p in ("", "reveal-") for a, b in PAIRS)


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, tuple(priority_choices.RULES))


def exercise(directory, centre, runs):
    from robot import rank_routes, return_walk, route_support

    class RiskScan(route_support.Scan):
        def select(self, scores):
            return rank_routes.MENU[priority_choices.choose(scores, "risk5", True).index]

    model = clearance_fit.predictors(directory.parent / "exp416")["bands"]
    examples = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[name][1][k] for k, name in examples.items() if k in runs[name][1]}
    for key in family_report.repeat_keys(choices, "risk5", base="bands"):
        histories, _, scores, _ = runs[examples[key]]
        scan = RiskScan(return_walk.SPEEDS, True, model)
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         histories[key], model, "risk5", scan=scan)
        np.testing.assert_array_equal(model(scan.inputs), scores[key][clearance_fit.METHODS.index("bands")])
        if scan.choice != choices[key]["risk5"]:
            raise ValueError("different online selection")
        print(examples[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   bands=choices[key]["bands"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    runs = priority_choices.replay(directory.parent, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    four, eight = route_support_report.across(rooms, ARMS)
    for name, data, metrics in (("summary", sets, prior.METRICS), ("transfer", transfer, frozen_sweep_report.METRICS),
                                ("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",))):
        arms = OLD if name == "transfer" else ARMS
        past = clearance_report.OLD if name == "transfer" else clearance_report.ARMS
        shared = [a for a in past if a in arms]
        midpost_report.check_prior(directory.parent / f"exp416/{name}.tsv", data, metrics, shared,
                                   ignore=set(past) - set(shared))
        contrasts = [(a, b) for a, b in CONTRASTS if a in arms]
        twin_report.summarize(out, name, data, metrics, arms=arms, seed=417, contrasts=contrasts,
                              show=("risk5", "reveal-risk5"))
        if name in ("summary", "transfer"):
            write(out / f"{name}-changes.tsv", list(clearance_report.changes(data, contrasts)))
    rows = list(priority_stages.records(runs, rooms, originals, sets, transfer))
    write(out / "menus.tsv", rows)
    write(out / "stages.tsv", list(priority_stages.totals(rows)))
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Risk5 choices on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
