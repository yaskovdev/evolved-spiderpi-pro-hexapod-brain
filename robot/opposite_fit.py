"""Exp403. Teach the same departures with either an empty bypass or the other occupied flank."""
import argparse
from pathlib import Path

import numpy as np

from robot import clutter_fit, clutter_trial, family_fit, leg_trial, opposite_trial as trial

FITS = ("own", "bare", "half", "swap")
METHODS = ("rank", "all", *FITS)


def compare(triple, index, histories, goals, x, y):
    from robot import post_pair_report

    bare, occupied, other = triple
    rows = [index.get(k) for k in triple]
    result = dict(condition=occupied[0], layout=occupied[1], seed=occupied[2],
                  empty_row=rows[0], occupied_row=rows[1], reflected_row=rows[2],
                  complete=0, same_history=0, same_inputs=0, different_clean=0, shared_clean=0)
    if None in rows or len({goals[i] for i in rows}) != 1:
        return result
    if not all(family_fit.matched(histories[bare], histories[k]) for k in (occupied, other)):
        return result
    _, i, j = rows
    a, b = y[[i, j], :, 2]
    result.update(complete=1, same_history=int(post_pair_report.same_inputs(histories[occupied], histories[other])),
                  same_inputs=int(np.array_equal(x[i], x[j])), different_clean=int(not np.array_equal(a, b)),
                  shared_clean=int(np.count_nonzero(a & b)))
    return result


def labels(y, triples):
    used = set()
    bare, half, swap = y.copy(), y.astype(float), y.copy()
    for empty, left, right in triples:
        group = {empty, left, right}
        if len(group) != 3 or used & group or min(group) < 0 or max(group) >= len(y):
            raise ValueError("expected distinct training departures")
        used.update(group)
        pair = [left, right]
        bare[pair] = np.minimum(y[pair], y[empty])
        half[pair] = y[pair].mean(axis=0)
        swap[pair] = y[pair].min(axis=0)
    return dict(own=y, bare=bare, half=half, swap=swap)


def examples(root, source):
    from robot import guard_report

    for expected, row in zip(trial.manifest(), guard_report.read(source / "reflections.tsv"), strict=True):
        if row != {k: str(v) for k, v in expected.items()}:
            raise ValueError("changed reflection manifest")
    groups, histories = family_fit.training_rooms(root)
    extra, scans = clutter_fit.load(source, False, schedule=trial.keys, draw=trial.draw)
    if groups.keys() & extra.keys():
        raise ValueError("repeated training room")
    groups.update(extra)
    histories.update(scans)
    variants = (*clutter_trial.VARIANTS, "other-side", "other-cross")
    keys, goals, x, y = family_fit.departures(groups, histories, variants)
    index = {k: i for i, k in enumerate(keys)}
    triples, audit = [], []
    for triple in trial.triples():
        row = compare(triple, index, histories, goals, x, y)
        if row["complete"]:
            triples.append(tuple(index[k] for k in triple))
        audit.append(dict(**row, included=int(triple[-1] in extra)))
    rows = [dict(row=i, condition=c, layout=layout, seed=s, goal=goals[i])
            for i, (c, layout, s) in enumerate(keys)]
    return family_fit.mark_default(x), labels(y, triples), rows, audit


def train(directory, out):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    x, targets, rows, audit = examples(directory.parent, out / "train")
    write(out / "departures.tsv", rows)
    write(out / "triples.tsv", audit)
    print(len(rows), "departures,", sum(r["complete"] for r in audit), "complete triples,",
          sum(r["same_history"] * r["different_clean"] for r in audit), "identical histories with different menus,",
          sum(r["same_inputs"] * r["different_clean"] for r in audit), "identical inputs with different menus",
          flush=True)
    family_fit.fit(out, x, targets, [r["seed"] for r in rows])


def predictors(root, out):
    models = {"rank": clutter_fit.predictors(root)["rank"]}
    with np.load(root / "exp402/all.npz") as z:
        models["all"] = family_fit.Predictor(z, "all")
    for method in FITS:
        with np.load(out / f"{method}.npz") as z:
            models[method] = family_fit.Predictor(z, method, fits=FITS)
            first = models["own"].predict
            np.testing.assert_array_equal(first.mean, z["mean"])
            np.testing.assert_array_equal(first.scale, z["scale"])
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360 and exp390 training data")
    parser.add_argument("out", type=Path, help="exp403 with audited reflections under train")
    args = parser.parse_args()
    train(args.directory, args.out)
