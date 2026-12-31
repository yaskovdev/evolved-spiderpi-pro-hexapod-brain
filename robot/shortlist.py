"""Exp406. Freeze the ordered fixed paths and both decisions from a single observation history."""
import argparse
from pathlib import Path

import numpy as np

from robot import clutter_report, leg_trial, set_fit

TOP = {"swap": "swaptop", "masspair": "masstop"}
METHODS = (*TOP, *TOP.values())


def ranking(scores):
    from robot import rank_routes

    passed = rank_routes.checks(scores)[1:]
    order = np.argsort(-scores[1:, rank_routes.TARGETS.index("clean")], kind="stable")
    return np.argsort(order) + 1, passed


def decisions(directory, source, out, name, models, *, verify):
    from robot import guard_report, rank_routes, region_report
    from robot.mat_replay import write

    frozen = directory.parent / "exp405"
    histories, original = clutter_report.choices(directory, source, frozen, name, verify=True, models=models)
    with np.load(frozen / f"{name}-scores.npz") as data:
        ix = [list(data["methods"]).index(m) for m in TOP]
        scores = data["scores"][:, ix]

    rows, ranks, checks = [], [], []
    for key, values in zip(histories, scores, strict=True):
        ref = original[key]
        row = {k: ref[k] for k in ("condition", "layout", "seed", "goal", "bend", *TOP)}
        for m, v in zip(TOP, values, strict=True):
            row[TOP[m]] = rank_routes.select(v, checked=False)
        rank, passed = zip(*(ranking(v) for v in values), strict=True)
        rows.append(row)
        ranks.append(rank)
        checks.append(passed)
    table = out / f"{name}-choices.tsv"
    archive = out / f"{name}-lists.npz"
    fields = dict(keys=list(histories), methods=list(TOP), paths=rank_routes.MENU[1:], targets=rank_routes.TARGETS,
                  ranks=np.asarray(ranks, dtype=np.uint8), passed=np.asarray(checks))
    if verify:
        for row, saved in zip(rows, guard_report.read(table), strict=True):
            if {k: str(v) for k, v in row.items()} != saved:
                raise ValueError("different shortlist decision")
        with np.load(archive) as data:
            for k, v in fields.items():
                np.testing.assert_array_equal(data[k], v, strict=True, err_msg=k)
    else:
        write(table, rows)
        np.savez_compressed(archive, **fields)
    print(name, len(rows), "departures", flush=True)
    return histories, {region_report.key(r): r for r in rows}, fields


def freeze(directory, out):
    leg_trial.controller(directory)
    root = directory.parent
    models = set_fit.predictors(root, root / "exp405")
    out.mkdir(parents=True, exist_ok=False)
    for name, source in (("gate", root / "exp397"), ("old", root / "exp360/test")):
        decisions(directory, source, out, name, models, verify=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp403 and exp405 fits and test histories")
    parser.add_argument("out", type=Path, help="new exp406 directory")
    args = parser.parse_args()
    freeze(args.directory, args.out)
