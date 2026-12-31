"""Exp418. Lock the evidence and both expert choices before reading the motion ledgers."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import family_fit, lane_fit, leg_trial, route_support_choices

PRIOR = dict(gate="exp404", centre="exp409", old="exp404")


def experts(root):
    from robot import mat_shadow

    models = {}
    for name in mat_shadow.EXPERTS:
        with np.load(root / "exp404" / name.removesuffix("pair") / f"{name}.npz") as z:
            models[name] = family_fit.Predictor(z, name, fits=lane_fit.FITS)
    return models


def choice(prefix, models):
    from robot import mat_shadow, rank_routes

    samples, views, _ = prefix
    scan = rank_routes.replay(prefix)
    labels = {k: rank_routes.select(model(scan.inputs)) for k, model in models.items()}
    x, y = views[-1, 11:13]
    axis = samples[-1, 2] + math.atan2(y, x)
    cue = mat_shadow.evidence(samples, views[:, 1], axis, math.hypot(x, y))
    switches = mat_shadow.switches(cue)
    decisions = {k: labels[v] for k, v in switches.items()}
    return dict(goal=scan.goal, bend=scan.original, **cue, **labels, **decisions)


def replay(root, out, *, verify):
    from robot import guard_report, post_pair_report, region_report
    from robot.mat_replay import write

    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    models = experts(root)
    runs = {}
    aliases = {}
    for name, source in route_support_choices.SOURCES.items():
        histories = post_pair_report.load(root / f"{source}.npz")
        rows = []
        for (condition, layout, seed), prefix in histories.items():
            decision = choice(prefix, models)
            signature = tuple(a.tobytes() for a in prefix)
            if aliases.setdefault(signature, decision) != decision:
                raise ValueError("different choices on identical histories")
            rows.append(dict(condition=condition, layout=layout, seed=seed, **decision))
        path = out / f"{name}-choices.tsv"
        if name in PRIOR:
            for row, prior in zip(rows, guard_report.read(root / PRIOR[name] / path.name), strict=True):
                if any(str(row[k]) != prior[k] for k in ("condition", "layout", "seed", "goal", "bend", *models)):
                    raise ValueError(f"changed exp404 recommendation in {name}")
        if verify:
            for row, locked in zip(rows, guard_report.read(path), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError(f"changed choice in {name}")
        else:
            write(path, rows)
        runs[name] = histories, {region_report.key(r): r for r in rows}
        print(name, len(rows), "departures", flush=True)
    if sum(len(h) for h, _ in runs.values()) != 2880:
        raise ValueError("incomplete departure set")
    print(len(aliases), "distinct byte histories", flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
