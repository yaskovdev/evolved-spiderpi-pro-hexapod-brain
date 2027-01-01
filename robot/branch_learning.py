"""Exp426 and exp441. Fit matched input comparisons with whole draws held out."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from robot import blank_turn_report, early_branch_report as prior, flank_trial, leg_trial, post_visibility, rank_fit


def folds():
    shuffled = np.random.default_rng(426).permutation(sorted(flank_trial.SEEDS))
    return {int(seed): i for i, group in enumerate(np.split(shuffled, 8)) for seed in group}


def histories(root):
    from robot import branch_readings as b, guard_report, post_pair_report, region_report

    source = root / "exp425"
    starts = prior.index(guard_report.read(source / "starts.tsv"))
    online = prior.index(guard_report.read(source / "online.tsv"))
    result = {}
    for room in post_visibility.ROOMS:
        saved = {}
        for step in (False, True):
            name = room + ("-step" if step else "")
            with np.load(root / f"exp414/{name}-scores.npz") as data:
                saved[step] = {tuple(k): v for k, v in zip(data["keys"], data["inputs"], strict=True)}
        for key, history in post_pair_report.load(source / f"{room}-online.npz").items():
            tag = room, *key[1:]
            start, row = starts.pop(tag), online.pop(tag)
            if (region_report.key(start) != key or region_report.key(row) != key
                    or row["departure"] != start["departure"]):
                raise ValueError("mismatched start or departure")
            if not int(start["at2"]):
                continue
            obs = b.replay(history, int(start["departure"]))
            expected = saved[bool(int(row["step"]))][(*key[:2], str(key[2]))]
            np.testing.assert_array_equal(obs[0][:, :-1], expected)
            result[tag] = obs
    if starts or online:
        raise ValueError("missing delivered histories")
    return result


def menus(root):
    from robot import guard_report, rank_routes, region_report

    source = root / "exp425"
    rows = blank_turn_report.indexed(source / "returns.tsv")
    for start in guard_report.read(source / "starts.tsv"):
        tag = prior.identity(start)
        key = tag[0], *region_report.key(start)
        arm = "reveal" if (*key, "reveal") in rows else "spinhold"
        base = rows[*key, arm]
        group = [base]
        if int(start["at2"]):
            group.extend(rows[*key, f"2-{p}"] for p in rank_routes.MENU[1:])
        # Exp425 writes both load durations into returns.tsv, not a separate audit table.
        yield tag, [blank_turn_report.score(r, r) for r in group]


def targets(group):
    return np.array([[1 - int(r["touch"]), int(r["hit"]), int(r["clean"]), int(r["any_load"])] for r in group])


def fit(x, y):
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(x.std(axis=(0, 1)), .05)
    z = (x - mean) / scale
    data = dict(mean=mean, scale=scale)
    for seed in rank_fit.SEEDS:
        for i, param in enumerate(rank_fit.fit(z, y, seed, point=True)):
            data[f"{seed}_{i}"] = param
    return data


def predictor(data):
    mean, scale = data["mean"], data["scale"]
    models = [[data[f"{s}_{i}"] for i in range(6)] for s in rank_fit.SEEDS]

    def predict(x):
        z = (x - mean) / scale
        return np.mean([expit(rank_fit.forward(z, model)) for model in models], axis=0)

    return predict


def split(keys, fold, assignment):
    test = np.array([assignment[k[2]] == fold for k in keys])
    if not test.any() or test.all():
        raise ValueError("empty fit or evaluation split")
    return ~test, test


def train(out, observations, labels, *, methods=None):
    from robot import branch_readings as b

    assignment = folds()
    keys = list(observations)
    if observations.keys() != labels.keys():
        raise ValueError("missing or extra training menus")
    torch.set_num_threads(1)
    for fold in sorted(set(assignment.values())):
        train, test = split(keys, fold, assignment)
        training = [k for k, include in zip(keys, train, strict=True) if include]
        y = np.stack([labels[k] for k in training])
        data = dict(training=training, held_out=[s for s, f in assignment.items() if f == fold])
        for method in b.METHODS if methods is None else methods:
            x = np.stack([b.design(observations[k], method) for k in training])
            params = fit(x, y)
            data.update({f"{method}_{k}": v for k, v in params.items()})
        np.savez_compressed(out / f"fold-{fold}.npz", **data)
        print("fold", fold, "trained on", len(y), "decisions, held out", test.sum(), flush=True)


def models(out, keys, fold, *, methods=None):
    from robot import branch_readings as b

    assignment = folds()
    train, test = split(keys, fold, assignment)
    with np.load(out / f"fold-{fold}.npz") as data:
        np.testing.assert_array_equal(data["held_out"], [s for s, f in assignment.items() if f == fold])
        np.testing.assert_array_equal(data["training"], [k for k, use in zip(keys, train, strict=True) if use])
        fitted = {int(k[2]) for k in data["training"]}
        if fitted.intersection(data["held_out"]):
            raise ValueError("a held-out draw reached the fit")
        result = {}
        for m in b.METHODS if methods is None else methods:
            fields = {k.removeprefix(m + "_"): data[k] for k in data.files if k.startswith(m + "_")}
            result[m] = predictor(fields)
    return [k for k, use in zip(keys, test, strict=True) if use], result


def choices(out, observations, *, verify, methods=None):
    from robot import branch_readings as b, guard_report, rank_routes
    from robot.mat_replay import write

    if methods is None:
        methods = b.METHODS
    keys = list(observations)
    assignment = folds()
    selected, scores = {}, {}
    for fold in sorted(set(assignment.values())):
        held, policies = models(out, keys, fold, methods=methods)
        for k in held:
            predictions = {m: p(b.design(observations[k], m)) for m, p in policies.items()}
            scores[k] = np.stack(list(predictions.values()))
            selected[k] = {m: rank_routes.select(v) for m, v in predictions.items()}
    rows = [dict(room=k[0], layout=k[1], seed=k[2], fold=assignment[k[2]], **selected[k]) for k in keys]
    data = dict(keys=keys, methods=methods, menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                scores=np.stack([scores[k] for k in keys]))
    table, archive = out / "choices.tsv", out / "scores.npz"
    if verify:
        for r, locked in zip(rows, guard_report.read(table), strict=True):
            if {k: str(v) for k, v in r.items()} != locked:
                raise ValueError("changed fold or selection")
        with np.load(archive) as z:
            for k, v in data.items():
                np.testing.assert_array_equal(z[k], v, err_msg=k)
    else:
        if table.exists() or archive.exists():
            raise FileExistsError("choices already locked")
        write(table, rows)
        np.savez_compressed(archive, **data)
    return selected, scores


def main(directory, out, verify, *, orders=False):
    leg_trial.controller(directory)
    from robot import branch_readings as b, rank_routes

    methods = b.HISTORIES if orders else b.METHODS
    root = directory.parent
    observations = histories(root)
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        labels = {k: targets(g) for k, g in menus(root) if len(g) == len(rank_routes.MENU)}
        train(out, observations, labels, methods=methods)
    selected, _ = choices(out, observations, verify=verify, methods=methods)
    print(len(selected), "decisions per method")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp414 and exp425")
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", action="store_true", help="exp441: separate orders from estimated motion")
    parser.add_argument("--verify", action="store_true", help="replay held-out choices without reading any outcomes")
    args = parser.parse_args()
    main(args.directory, args.out, args.verify, orders=args.orders)
