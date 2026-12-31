"""Exp404. Cross the training passage with the outcome on the other occupied flank."""
import argparse
from pathlib import Path

import numpy as np

from robot import clutter_fit, family_fit, lane_trial as trial, leg_trial, opposite_fit, opposite_trial

GEOMETRIES = ("loose", "lane")
FITS = ("loose", "loosepair", "lane", "lanepair")
METHODS = ("rank", "swap", *FITS)


def rooms(root, source, lane):
    if lane:
        return clutter_fit.load(source, False, schedule=trial.keys, draw=trial.draw)
    old, old_scans = clutter_fit.load(root / "exp390/train", False)
    new, new_scans = clutter_fit.load(root / "exp403/train", False,
                                      schedule=opposite_trial.keys, draw=opposite_trial.draw)
    groups, histories = {}, {}
    for k in trial.keys(False):
        motions, scans = (new, new_scans) if "-other-" in k[1] else (old, old_scans)
        groups[k] = motions[k]
        if k in scans:
            histories[k] = scans[k]
    return groups, histories


def examples(groups, histories, name):
    variants = tuple(dict.fromkeys(k[1].split("-", 1)[1] for k in groups))
    keys, goals, x, y = family_fit.departures(groups, histories, variants)
    pairs = family_fit.families(keys, histories, goals)
    if any(len(batch) > 2 for batch in pairs):
        raise ValueError("more than two flanks per training draw")
    labels = family_fit.labels(y, pairs)
    rows = []
    for family, batch in enumerate(pairs):
        for i in batch:
            c, layout, seed = keys[i]
            rows.append(dict(row=i, condition=c, layout=layout, seed=seed, goal=goals[i], family=family,
                             paired=int(len(batch) == 2),
                             changed_clean=int((y[i, :, 2] != labels["all"][i, :, 2]).sum())))
    targets = {name: y, name + "pair": labels["all"]}
    return family_fit.mark_default(x), targets, sorted(rows, key=lambda r: r["row"])


def train(directory, out):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    source = out / "train"
    for expected, row in zip(trial.manifest(), guard_report.read(source / "placements.tsv"), strict=True):
        if row != {k: str(v) for k, v in expected.items()}:
            raise ValueError("changed training placement")
    for name in GEOMETRIES:
        groups, scans = rooms(directory.parent, source, name == "lane")
        x, targets, rows = examples(groups, scans, name)
        dest = out / name
        dest.mkdir(exist_ok=True)
        write(dest / "departures.tsv", rows)
        print(name, len(groups), "starts,", len(rows), "departures,",
              sum(r["paired"] for r in rows) // 2, "pairs", flush=True)
        family_fit.fit(dest, x, targets, [r["seed"] for r in rows])


def predictors(root, out):
    models = {"rank": clutter_fit.predictors(root)["rank"]}
    with np.load(root / "exp403/swap.npz") as z:
        models["swap"] = family_fit.Predictor(z, "swap", fits=opposite_fit.FITS)
    for name in GEOMETRIES:
        for method in (name, name + "pair"):
            with np.load(out / name / f"{method}.npz") as z:
                models[method] = family_fit.Predictor(z, method, fits=FITS)
                if method != name:
                    np.testing.assert_array_equal(models[name].predict.mean, z["mean"])
                    np.testing.assert_array_equal(models[name].predict.scale, z["scale"])
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390 and exp403 training data")
    parser.add_argument("out", type=Path, help="exp404 containing audited Lane starts under train")
    args = parser.parse_args()
    train(args.directory, args.out)
