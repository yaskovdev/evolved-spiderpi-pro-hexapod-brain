"""Exp416. Lock route probabilities from delivered histories without opening a test scene."""
import argparse
from pathlib import Path

import numpy as np

from robot import clearance_fit, leg_trial, route_support_choices


def choose(histories, models, controls):
    from robot import rank_routes, region_report, route_support

    rows, scores, positive = [], [], []
    for (key, prefix), old in zip(histories.items(), controls, strict=True):
        scan = rank_routes.replay(prefix)
        if (region_report.key(old) != key or int(old["goal"]) != scan.goal or float(old["bend"]) != scan.original):
            raise ValueError("changed departure or proposal")
        x = route_support.inputs(scan, prefix[0], prefix[1][:, 4:11], "history")
        forecasts = {name: model.forecast(x) for name, model in models.items()}
        choices = {m: rank_routes.select(v) for m, (v, _) in forecasts.items()}
        rows.append(dict(condition=key[0], layout=key[1], seed=key[2], goal=scan.goal, bend=scan.original,
                         history=old["history"], line=old["line"], **choices))
        scores.append([v for v, _ in forecasts.values()])
        positive.append([p for _, p in forecasts.values() if p is not None])
    return rows, dict(keys=list(histories), methods=list(models), menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                      scores=np.stack(scores), positive_methods=("bands", "shuffle"), positive=np.stack(positive))


def replay(root, out, *, verify):
    from robot import guard_report, post_pair_report, region_report
    from robot.mat_replay import write

    models = clearance_fit.predictors(out)
    runs = {}
    for name, source in route_support_choices.SOURCES.items():
        histories = post_pair_report.load(root / f"{source}.npz")
        table, archive = out / f"{name}-choices.tsv", out / f"{name}-scores.npz"
        rows, data = choose(histories, models, guard_report.read(root / "exp415" / table.name))
        if verify:
            for row, locked in zip(rows, guard_report.read(table), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("different choice")
            with np.load(archive) as z:
                for k, v in data.items():
                    np.testing.assert_array_equal(z[k], v, err_msg=k)
        else:
            if table.exists() or archive.exists():
                raise FileExistsError(f"already locked: {name}")
            write(table, rows)
            np.savez_compressed(archive, **data)
        print(name, len(rows), "forecasts", flush=True)
        runs[name] = (histories, {region_report.key(r): r for r in rows},
                      dict(zip(histories, data["scores"], strict=True)),
                      dict(zip(histories, data["positive"], strict=True)))
    if sum(len(r[0]) for r in runs.values()) != 2880:
        raise ValueError("missing departures")
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
