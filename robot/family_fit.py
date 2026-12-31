"""Exp402. Learn a route's own outcome, the family mean or the intersection on identical training rows."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import clutter_fit, clutter_trial, leg_trial, rank_fit

FITS = ("local", "mean", "all")
METHODS = ("rank", "cross", *FITS)


def matched(left, right):
    """Allow different echoes and sectors, not a different motion, clock or mat estimate."""
    a, b, c = left
    x, y, z = right
    return all(np.array_equal(u, v, equal_nan=True) for u, v in
               ((a[:, :3], x[:, :3]), (b[:, :4], y[:, :4]), (b[:, 11:], y[:, 11:]), (c, z)))


def families(keys, histories, goals):
    candidates = defaultdict(list)
    for i, ((condition, _, seed), goal) in enumerate(zip(keys, goals, strict=True)):
        groups = candidates[condition, seed, goal]
        for group in groups:
            if matched(histories[keys[group[0]]], histories[keys[i]]):
                group.append(i)
                break
        else:
            groups.append([i])
    return [group for groups in candidates.values() for group in groups]


def labels(outcomes, groups):
    if sorted(i for group in groups for i in group) != list(range(len(outcomes))):
        raise ValueError("every departure must belong to exactly one family")
    mean = np.empty_like(outcomes, dtype=float)
    common = np.empty_like(outcomes)
    for group in groups:
        mean[group] = outcomes[group].mean(axis=0)
        common[group] = outcomes[group].min(axis=0)
    return dict(local=outcomes, mean=mean, all=common)


def mark_default(x):
    # Keeping the adaptive default and fixing its current offsets differ in other rooms.
    flag = np.zeros_like(x[..., :1])
    flag[..., 0, 0] = 1.
    return np.concatenate((x, flag), axis=-1)


def training_rooms(root):
    groups, histories = clutter_fit.load(root / "exp360/train", True)
    extra, scans = clutter_fit.load(root / "exp390/train", False)
    if groups.keys() & extra.keys():
        raise ValueError("repeated training scene")
    groups.update(extra)
    histories.update(scans)
    return groups, histories


def departures(groups, histories, variants):
    keys, xs, ys = [], [], []
    for variant in variants:
        subset = {k: g for k, g in groups.items() if k[1].split("-", 1)[1] == variant}
        observed = {k: histories[k] for k in subset if k in histories}
        x, y, seeds = rank_fit.examples(subset, observed)
        np.testing.assert_array_equal(seeds, [k[2] for k in observed])
        keys.extend(observed)
        xs.append(x)
        ys.append(y)
    if len(keys) != len(histories) or set(keys) != histories.keys():
        raise ValueError("missing or repeated training departure")
    goals = [int(groups[k]["spinhold"]["goal"]) for k in keys]
    return keys, goals, np.concatenate(xs), np.concatenate(ys)


def examples(root):
    groups, histories = training_rooms(root)
    keys, goals, x, y = departures(groups, histories, clutter_trial.VARIANTS)
    batches = families(keys, histories, goals)
    targets = labels(y, batches)
    audit = []
    for family, batch in enumerate(batches):
        for i in batch:
            condition, layout, seed = keys[i]
            different = targets["local"][i] != targets["all"][i]
            audit.append(dict(row=i, condition=condition, layout=layout, seed=seed, goal=goals[i],
                              family=family, size=len(batch), identical=sum(np.array_equal(x[i], x[j]) for j in batch),
                              changed_clean=int(different[:, 2].any()),
                              changed_options=int(different.any(axis=1).sum())))
    return mark_default(x), targets, sorted(audit, key=lambda r: r["row"])


def train(directory, out):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    x, targets, rows = examples(directory.parent)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "families.tsv", rows)
    print(len(rows), "departures,", sum(r["size"] > 1 for r in rows), "matched,",
          sum(r["changed_clean"] for r in rows), "changed clean", flush=True)
    fit(out, x, targets, [r["seed"] for r in rows])


def fit(out, x, targets, draws):
    seeds = np.unique(draws)
    rank_fit.check_seeds(seeds)
    np.savez_compressed(out / "training.npz", inputs=x, **targets)
    for method in targets:
        print(method, flush=True)
        params = rank_fit.parameters(x, targets[method], seeds, methods=("point",))
        np.savez_compressed(out / f"{method}.npz", **params, objective=method)


class Predictor:
    def __init__(self, archive, method, *, fits=FITS, scoring="point"):
        if method not in fits or str(archive["objective"]) != method:
            raise ValueError("wrong family target")
        self.predict = rank_fit.Predictor(archive, scoring)

    def __call__(self, inputs):
        return self.predict(mark_default(inputs))


def predictors(root, out):
    originals = clutter_fit.predictors(root)
    result = {name: originals[name] for name in ("rank", "cross")}
    for method in FITS:
        with np.load(out / f"{method}.npz") as z:
            result[method] = Predictor(z, method)
            first = result["local"].predict
            np.testing.assert_array_equal(first.mean, z["mean"])
            np.testing.assert_array_equal(first.scale, z["scale"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360 and exp390 training data")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.directory, args.out)
