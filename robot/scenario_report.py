"""Exp377. Compare two-sided gains with pooling and a placebo split of the very same rooms."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import decoy_trial, leg_trial, rank_fit, scenario_choices as choices, spread_choices, spread_report

METHODS = (*rank_fit.METHODS, *choices.METHODS)
ARMS = (*decoy_trial.CONTROLS, *METHODS)


def checked(out, pilot):
    from robot import guard_report, region_report

    prefixes = spread_choices.histories(out.parent, pilot)
    bank, predictors = choices.library(out.parent)
    rows, _ = choices.choose(prefixes, bank, predictors)
    if guard_report.read(out / "choices.tsv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("choices do not reproduce from observations")
    selected = {region_report.key(r): r for r in rows}
    groups = spread_report.walks(out.parent, pilot, selected, choices.METHODS)
    online = []
    for i in choices.examples(rows):
        row = rows[i]
        audit = groups[region_report.key(row)]["sides"]["audit"]
        online.append({**{k: str(v) for k, v in row.items()}, "changed": str(int(bool(audit["change_tick"])))})
    path = out / "online.tsv"
    if (online or path.exists()) and online != guard_report.read(path):
        raise ValueError("missing or different online replays")
    return groups, prefixes


def joints(pairs):
    for mode in decoy_trial.MODES:
        rows = [r for r in pairs if r["mode"] == mode]
        n = len(rows)
        draw = np.random.default_rng(377).multinomial(n, np.full(n, 1. / n), size=10000)
        data = {a: np.array([r[a] for r in rows]) for a in ARMS}
        yield from spread_report.joint(rows, np.vstack((np.ones(n), draw)), data, "sides")


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    groups, prefixes = checked(out, pilot)
    sets = spread_report.cells(groups)
    tables = defaultdict(list)
    for name, row in spread_report.estimates(sets, seed=377, arms=ARMS, target="sides", include_thin=False):
        tables[name].append(row)
    for name, row in spread_report.transitions(sets, METHODS):
        tables[name].append(row)
    tables["pairs"] = [r for r, _, _ in spread_report.paired(groups, prefixes, METHODS)]
    tables["joint"] = list(joints(tables["pairs"]))
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    for row in tables["summary"]:
        if (row["mode"], row["family"]) in (("both+mixed", "test"), ("silent", "twin")):
            print(row["family"], row["arm"], *(round(row[m], 2) for m in spread_report.METRICS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
