"""Exp417. Change only the decision rule on the frozen exp416 probabilities."""
import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np

from robot import clearance_choices, clearance_fit, leg_trial

RULES = {
    "bands": ("bands", "clean", True),
    "risk5": ("bands", "risk5", True),
    "risk1": ("bands", "risk1", True),
    "near5": ("bands", "near5", True),
    "open-clean": ("bands", "clean", False),
    "open-risk5": ("bands", "risk5", False),
    "open-risk1": ("bands", "risk1", False),
    "open-near5": ("bands", "near5", False),
    "outcome": ("outcome", "clean", True),
    "outcome-risk5": ("outcome", "risk5", True),
}


class Choice(NamedTuple):
    admitted: np.ndarray
    retained: np.ndarray
    index: int


def choose(scores, rule, checked):
    from robot import rank_routes

    checks = rank_routes.checks(scores)
    admitted = checks.all(axis=1) if checked else np.ones(len(scores), bool)
    if not admitted.any():
        admitted[0] = True
    clear, _, clean, _ = scores.T
    rank = clean
    if rule == "risk5":
        retained = admitted & (clear >= clear[admitted].max() - .05)
    elif rule == "risk1":
        retained = admitted & (clear > clear[admitted].max() - .01)
    elif rule == "near5":
        retained = admitted & (clean >= clean[admitted].max() - .05)
        rank = clear
    elif rule == "clean":
        retained = admitted
    else:
        raise ValueError(f"unknown priority: {rule}")
    return Choice(admitted, retained, int(np.where(retained, rank, -np.inf).argmax()))


def decisions(scores):
    by_model = dict(zip(clearance_fit.METHODS, scores, strict=True))
    return {name: choose(by_model[model], rule, checked) for name, (model, rule, checked) in RULES.items()}


def replay(root, out, *, verify):
    from robot import guard_report, rank_routes
    from robot.mat_replay import write

    runs = clearance_choices.replay(root, root / "exp416", verify=True)
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    for name, (_, rows, scores, _) in runs.items():
        table = out / f"{name}-choices.tsv"
        for key, row in rows.items():
            labels = {m: rank_routes.MENU[c.index] for m, c in decisions(scores[key]).items()}
            if any(labels[m] != row[m] for m in ("bands", "outcome")):
                raise ValueError("changed Checked Clean choice")
            row.update(labels)
        if verify:
            for row, locked in zip(rows.values(), guard_report.read(table), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("changed priority decision")
        else:
            if table.exists():
                raise FileExistsError(table)
            write(table, list(rows.values()))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
