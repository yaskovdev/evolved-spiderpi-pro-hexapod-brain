"""Exp422. Evaluate the frozen switches, including visits without a departure."""
import argparse
from pathlib import Path

import numpy as np

from robot import bank_choices, bank_report, family_report, gain_choices, gain_sweep, leg_trial, outcome_bank
from robot import practice_fit, practice_report, route_support_online, route_support_report

METHODS = (*bank_report.METHODS, *gain_choices.RULES)


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, METHODS)


def records(root, runs, rooms, originals, sets, transfer, *, methods=METHODS):
    from robot import guard_report

    old = guard_report.read(root / "exp421/menus.tsv")
    visits = bank_report.records(root, runs, rooms, originals, sets, transfer, methods=methods)
    for row, previous in zip(visits, old, strict=True):
        if any(("" if row[k] is None else str(row[k])) != v for k, v in previous.items()):
            raise ValueError("changed exp421 motion, choice or probability error")
        key = "view-mid-" + row["condition"].split("-")[0], row["layout"], row["seed"]
        choice = runs[row["source"]][1].get(key, {})
        yield dict(row, **{k: choice.get(k) for k in ("gain_delta", "own_delta", "reverse_delta", "guard_ok")})


def exercise(directory, centre, runs):
    from robot import return_walk, route_support

    class GainScan(route_support.Scan):
        def select(self, scores):
            return gain_choices.compare(*scores)["gain"]

    root = directory.parent
    practice = practice_fit.predictors(root / "exp420")["practice"]
    ratio = outcome_bank.load(root, root / "exp421")

    def predict(x):
        return practice(x), ratio(x)

    sources = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in sources.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "gain", base="practice"):
        histories, _, scores, _ = runs[sources[key]]
        scan = GainScan(return_walk.SPEEDS, True, predict, "paired")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         histories[key], predict, "gain", scan=scan)
        for method, values in zip(("practice", "ratio"), predict(scan.inputs), strict=True):
            np.testing.assert_array_equal(values, scores[key][bank_choices.FORECASTS.index(method)])
        row = choices[key]
        if scan.choice != row["gain"]:
            raise ValueError("different online switch")
        print(sources[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)),
                   arm=scan.choice, practice=row["practice"], ratio=row["ratio"],
                   delta=row["gain_delta"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    root = directory.parent
    runs = gain_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    rows = list(records(root, runs, rooms, originals, sets, transfer))
    if len(rows) != 5120:
        raise ValueError("incomplete visit set")
    bounds, curves = gain_sweep.tables(rows)
    write(out / "menus.tsv", rows)
    write(out / "bounds.tsv", bounds)
    write(out / "cuts.tsv", curves)
    write(out / "common.tsv", [row for rule in gain_choices.RULES for row in gain_sweep.common(curves, rule)])
    practice_report.summaries(out, rooms, sets, transfer, controls=bank_report.METHODS,
                              candidates=tuple(gain_choices.RULES), primary="gain", seed=422, previous=root / "exp421")
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Gain motions in MuJoCo")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
