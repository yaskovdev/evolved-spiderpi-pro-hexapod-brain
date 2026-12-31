"""Exp414. Freeze a menu choice per delivered departure before reading the motion tables."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, route_support_fit as fit

SOURCES = {"gate": "exp397/histories", "centre": "exp409/centre/histories", "old": "exp360/test/histories",
           "gate-step": "exp413/gate", "centre-step": "exp413/centre"}


def choose(histories, models):
    from robot import rank_routes, route_support

    rows, inputs, scores = [], [], []
    for (condition, layout, seed), prefix in histories.items():
        scan = rank_routes.replay(prefix)
        x = {m: route_support.inputs(scan, prefix[0], prefix[1][:, 4:11], m) for m in models}
        values = {m: model(x[m]) for m, model in models.items()}
        choices = {m: rank_routes.select(v) for m, v in values.items()}
        rows.append(dict(condition=condition, layout=layout, seed=seed, goal=scan.goal, bend=scan.original, **choices))
        inputs.append(scan.inputs)
        scores.append(np.stack(list(values.values())))
    data = dict(keys=list(histories), inputs=np.stack(inputs), scores=np.stack(scores), methods=list(models),
                menu=rank_routes.MENU, targets=rank_routes.TARGETS)
    return rows, data


def replay(root, out, models, *, verify):
    from robot import guard_report, post_pair_report, region_report
    from robot.mat_replay import write

    runs = {}
    for name, source in SOURCES.items():
        histories = post_pair_report.load(root / f"{source}.npz")
        rows, data = choose(histories, models)
        table, archive = out / f"{name}-choices.tsv", out / f"{name}-scores.npz"
        if not name.endswith("-step"):
            with np.load(root / "exp410" / archive.name) as z:
                for k in ("keys", "inputs", "menu", "targets"):
                    np.testing.assert_array_equal(data[k], z[k])
                np.testing.assert_array_equal(data["scores"][:, 0], z["scores"][:, list(z["methods"]).index("paired")])
            for r, old in zip(rows, guard_report.read(root / "exp410" / table.name), strict=True):
                if any(str(r[k]) != old[k] for k in ("condition", "layout", "seed", "goal", "bend", "paired")):
                    raise ValueError("changed Paired choice")
        if verify:
            for r, old in zip(rows, guard_report.read(table), strict=True):
                if {k: str(v) for k, v in r.items()} != old:
                    raise ValueError("changed choice")
            with np.load(archive) as z:
                for k, v in data.items():
                    np.testing.assert_array_equal(z[k], v, err_msg=k)
        else:
            if table.exists() or archive.exists():
                raise FileExistsError(f"choices already frozen: {name}")
            write(table, rows)
            np.savez_compressed(archive, **data)
        print(name, len(rows), "departures", flush=True)
        runs[name] = histories, {region_report.key(r): r for r in rows}
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    base = args.directory.parent
    replay(base, args.out, fit.predictors(base, args.out), verify=False)
