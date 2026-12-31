"""Exp421. Freeze whole-menu forecasts before joining any evaluation outcome."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, outcome_bank, practice_choices, practice_fit

FORECASTS = ("practice", *outcome_bank.METHODS)


def replay(root, out, *, verify):
    from robot import guard_report, rank_routes
    from robot.mat_replay import write

    bank = outcome_bank.load(root, out)
    practice = practice_fit.predictors(root / "exp420")["practice"]
    runs = practice_choices.replay(root, root / "exp420", verify=True)
    aliases = {}
    for name, (histories, decisions) in runs.items():
        table, archive = out / f"{name}-choices.tsv", out / f"{name}-scores.npz"
        scores, counts = {}, {}
        for key, row in decisions.items():
            inputs = rank_routes.replay(histories[key]).inputs
            values, counts[key] = bank.forecast(inputs)
            scores[key] = np.stack((practice(inputs), *values))
            labels = {m: rank_routes.select(v) for m, v in zip(FORECASTS, scores[key], strict=True)}
            if labels["practice"] != row["practice"]:
                raise ValueError("changed control prediction")
            row.update(labels)
            old = aliases.setdefault(inputs.tobytes(), (scores[key], counts[key]))
            np.testing.assert_array_equal(old[0], scores[key])
            np.testing.assert_array_equal(old[1], counts[key])
        data = dict(keys=list(decisions), methods=FORECASTS, menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                    scores=np.stack(list(scores.values())), effective=np.stack(list(counts.values())))
        if verify:
            for row, locked in zip(decisions.values(), guard_report.read(table), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("changed selector")
            with np.load(archive) as z:
                for k, v in data.items():
                    np.testing.assert_array_equal(z[k], v, err_msg=k)
        else:
            if table.exists() or archive.exists():
                raise FileExistsError(name)
            write(table, list(decisions.values()))
            np.savez_compressed(archive, **data)
        runs[name] = histories, decisions, scores, counts
        print(name, len(scores), "forecasts", flush=True)
    if len(aliases) != 1947 or sum(len(r[1]) for r in runs.values()) != 2880:
        raise ValueError("different evaluation inputs")
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
