"""Exp422. Freeze switches between two checked routes without consulting their outcomes."""
import argparse
from pathlib import Path

from robot import bank_choices, leg_trial

# The inherited exp418 field "reverse" already names a different control.
RULES = {"gain": "gain_delta", "guard": "gain_delta", "own": "own_delta", "reverse-gain": "reverse_delta"}


def margin(row, rule):
    if row["practice"] == row["ratio"] or (rule == "guard" and not row["guard_ok"]):
        return None
    return row[RULES[rule]]


def compare(practice, ratio):
    from robot import rank_routes

    a, b = rank_routes.select(practice), rank_routes.select(ratio)
    i, j = rank_routes.MENU.index(a), rank_routes.MENU.index(b)
    row = dict(practice=a, ratio=b, gain_delta=float(ratio[j, 0] - ratio[i, 0]),
               own_delta=float(ratio[j, 0] - practice[i, 0]), reverse_delta=float(practice[j, 0] - practice[i, 0]),
               guard_ok=int((ratio[j, 1:] >= ratio[i, 1:]).all()))
    for rule in RULES:
        value = margin(row, rule)
        row[rule] = b if value is not None and value > 0 else a
    return row


def replay(root, out, *, verify):
    from robot import guard_report
    from robot.mat_replay import write

    runs = bank_choices.replay(root, root / "exp421", verify=True)
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    p, r = (bank_choices.FORECASTS.index(m) for m in ("practice", "ratio"))
    aliases = {}
    for name, (_, choices, scores, _) in runs.items():
        path = out / f"{name}-choices.tsv"
        for key, row in choices.items():
            pair = scores[key][[p, r]]
            decision = compare(*pair)
            if any(row[m] != decision[m] for m in ("practice", "ratio")):
                raise ValueError("different route proposal")
            if aliases.setdefault(pair.tobytes(), decision) != decision:
                raise ValueError("different switches on identical forecasts")
            row.update(decision)
        if verify:
            for row, locked in zip(choices.values(), guard_report.read(path), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("changed forecast, margin or switch")
        else:
            write(path, list(choices.values()))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
