"""Exp318. Count the same starts in each arm, including all forced stops and contacts during lowering."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_trial, guard_report, leg_report, path_correction
from robot import region_report, return_body
from robot.mat_replay import write

ARMS = (*correction_trial.CONTROLS, *path_correction.ARMS)


def key(row):
    return *region_report.key(row), row["arm"]


def check(index, directory):
    prior = {key(r): r for study in ("exp310", "exp314")
             for r in guard_report.read(directory / study / "returns.tsv")}
    count = 0
    for k, row in index.items():
        if row["arm"] in correction_trial.CONTROLS and row["layout"] != "slot":
            for field in ("walk", "stop", "touch", "hit", "clean", "contact_s"):
                if prior[k][field] != row[field]:
                    raise ValueError(f"changed control {k} {field}")
            count += 1
    print(count, "control rows reproduced")


def totals(rows):
    score = leg_report.totals(rows)
    score["contact_s"] = sum(float(r["contact_s"]) for r in rows)
    return dict(**score, edge=sum(r["stop"] == "edge" for r in rows),
                first_unconfirmed=sum(int(r["first_unconfirmed"]) for r in rows),
                forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows),
                changed=sum(int(r["changes"]) > 0 for r in rows),
                **{k: sum(int(r[k]) for r in rows) for k in ("changes", "stops", "rotations", "past")})


def interventions(out, cases):
    for condition, layout, seed in cases:
        with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
            for arm in ("region", *path_correction.ARMS):
                log, commands = z[f"{arm}_correction"], z[f"{arm}_action"]
                angle = log[:, 3]
                yield dict(condition=condition, layout=layout, seed=seed, arm=arm, decisions=len(log),
                           forward=int((log[:, 1] > 0.).sum()), sent_s=(commands[:, 1] > 0.).sum() / return_body.HZ,
                           rotated=int((angle != 0.).sum()), clipped=int((abs(angle) >= np.pi / 4 - 1e-10).sum()),
                           reversed=int((angle[1:] * angle[:-1] < 0.).sum()),
                           held=int((log[:, 4] > 0.).sum()), held_rotated=int(((angle != 0.) & (log[:, 4] > 0.)).sum()))


def report(out, audit, prior):
    rows = guard_report.read(out / "returns.tsv")
    index = {key(r): r for r in rows}
    starts = {}
    for condition, layout in correction_trial.GROUPS:
        first = apartment_trial.FIRST if layout == "patch" else return_body.REVERSED
        starts[condition, layout] = [(condition, layout, first + i) for i in range(48)]
    expected = {(*case, a) for batch in starts.values() for case in batch for a in ARMS}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError("unpaired trial")
    if prior:
        check(index, prior)
    if audit:
        for group in starts:
            leg_report.audit([r for r in rows if (r["condition"], r["layout"]) == group], out)
        cases = [case for group in starts.values() for case in group]
        write(out / "interventions.tsv", list(interventions(out, cases)))
    starts["ordinary", "chair+wall"] = starts["ordinary", "chair"] + starts["ordinary", "wall"]
    starts["stress", "all"] = [k for (c, _), group in starts.items() if c in ("silent", "blind") for k in group]
    summary, pairs = [], []
    for (condition, layout), group in starts.items():
        common = dict(condition=condition, layout=layout)
        arms = {a: [index[(*case, a)] for case in group] for a in ARMS}
        for arm, batch in arms.items():
            result = dict(**common, arm=arm, **totals(batch))
            summary.append(result)
            if layout in ("chair+wall", "slot", "patch", "all"):
                print(condition, layout, arm, *(result[k] for k in ("touch", "hit", "clean", "timeout")))
        for base, arm in combinations(ARMS, 2):
            for metric in region_report.METRICS:
                delta = [int(a[metric]) - int(b[metric]) for a, b in zip(arms[arm], arms[base], strict=True)]
                pairs.append(dict(**common, arm=arm, base=base, metric=metric, n=len(delta),
                                  added=delta.count(1), removed=delta.count(-1), net=sum(delta)))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore the 500 Hz contacts from local runs")
    parser.add_argument("--prior", type=Path, help="directory containing exp310 and exp314")
    args = parser.parse_args()
    report(args.out, args.audit, args.prior)
