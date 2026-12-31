"""Exp421. Compare forecasts on all options and landings on all visits, including failed searches."""
import argparse
from pathlib import Path

import numpy as np

from robot import bank_choices, clearance_scores, family_report, leg_trial, outcome_bank, practice_report
from robot import route_support_online, route_support_report

METHODS = (*practice_report.METHODS, *outcome_bank.METHODS)


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, METHODS)


def losses(row, scores):
    from robot import rank_routes

    if bool(row["departure"]) != (scores is not None):
        raise ValueError("unmatched forecast")
    result = {}
    for metric, mask, column in (("contact", "touch", "clear"), ("clean", "clean", "clean")):
        if scores is None:
            errors = [None] * len(bank_choices.FORECASTS)
        else:
            truth = (row[mask] >> np.arange(len(rank_routes.MENU))) & 1
            prediction = scores[:, :, rank_routes.TARGETS.index(column)]
            if metric == "contact":
                prediction = 1 - prediction
            errors = np.mean((prediction - truth)**2, axis=1)
        for method, error in zip(bank_choices.FORECASTS, errors, strict=True):
            result[f"{metric}_{method}"] = error
    return result


def records(root, runs, rooms, originals, sets, transfer, *, methods=METHODS):
    from robot import guard_report

    old = guard_report.read(root / "exp420/menus.tsv")
    visits = practice_report.ledger(root, runs, rooms, originals, sets, transfer, methods=methods)
    for row, previous in zip(visits, old, strict=True):
        if any(str(row[k]) != v for k, v in previous.items()):
            raise ValueError("changed exp420 motion, menu or choice")
        key = "view-mid-" + row["condition"].split("-")[0], row["layout"], row["seed"]
        scores, counts = runs[row["source"]][2:]
        slots, tables = counts.get(key, (None, None))
        yield dict(row, effective_slots=slots, effective_tables=tables, **losses(row, scores.get(key)))


def exercise(directory, out, centre, runs):
    from robot import return_walk, route_support

    model = outcome_bank.load(directory.parent, out)
    sources = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in sources.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "ratio", base="whole"):
        histories, _, scores, _ = runs[sources[key]]
        scan = route_support.Scan(return_walk.SPEEDS, True, model, "paired")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         histories[key], model, "ratio", scan=scan)
        np.testing.assert_array_equal(model(scan.inputs), scores[key][bank_choices.FORECASTS.index("ratio")])
        if scan.choice != choices[key]["ratio"]:
            raise ValueError("different online recommendation")
        print(sources[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)),
                   arm=scan.choice, whole=choices[key]["whole"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    root = directory.parent
    runs = bank_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    rows = list(records(root, runs, rooms, originals, sets, transfer))
    if len(rows) != 5120:
        raise ValueError("incomplete visit set")
    write(out / "menus.tsv", rows)
    metrics = clearance_scores.summarize(rows, seed=421, primary="ratio", forecasts=bank_choices.FORECASTS,
                                         metrics=("contact", "clean"))
    write(out / "forecasts.tsv", list(metrics))
    practice_report.summaries(out, rooms, sets, transfer, controls=practice_report.METHODS,
                              candidates=outcome_bank.METHODS, primary="ratio", seed=421, previous=root / "exp420")
    if online:
        write(out / "online.tsv", list(exercise(directory, out, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Ratio decisions in MuJoCo")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
