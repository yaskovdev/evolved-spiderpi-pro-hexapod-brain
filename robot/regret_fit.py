"""Exp410. Compare the worst gain with subtracting the two worst outcomes."""
import argparse
from pathlib import Path

import numpy as np
from torch.nn import functional as F

from robot import family_fit, lane_fit, leg_trial, rank_fit

FITS = ("local", "mean", "floor", "paired")
METHODS = (*lane_fit.METHODS, *FITS)


def relative(values):
    return values - values[..., :1, :]


def labels(outcomes, groups):
    own = relative(outcomes.astype(float))
    gains = family_fit.labels(own, groups)
    floor = relative(family_fit.labels(outcomes.astype(float), groups)["all"])
    if np.any(gains["all"] > floor):
        raise ValueError("a minimum gain cannot exceed the difference of minima")
    return dict(local=own, mean=gains["mean"], floor=floor, paired=gains["all"])


def loss(scores, targets):
    return F.mse_loss(relative(scores), targets)


def examples(root):
    from robot import guard_report, region_report

    source = root / "exp404"
    histories, keys, goals, inputs, outcomes = {}, [], [], [], []
    for name in lane_fit.GEOMETRIES:
        groups, scans = lane_fit.rooms(root, source / "train", name == "lane")
        x, targets, rows = lane_fit.examples(groups, scans, name)
        with np.load(source / name / "training.npz") as old:
            np.testing.assert_array_equal(x, old["inputs"])
            for method, y in targets.items():
                np.testing.assert_array_equal(y, old[method])
        for row, ref in zip(rows, guard_report.read(source / name / "departures.tsv"), strict=True):
            if {k: str(v) for k, v in row.items()} != ref:
                raise ValueError("different training departure")
            keys.append(region_report.key(row))
            goals.append(row["goal"])
        inputs.append(x)
        outcomes.append(targets[name])
        histories.update(scans)
    if len(keys) != len(histories) or set(keys) != histories.keys():
        raise ValueError("missing or duplicated departure")
    x = np.concatenate(inputs)
    families = family_fit.families(keys, histories, goals)
    targets = labels(np.concatenate(outcomes), families)
    rows = []
    for family, batch in enumerate(families):
        for i in batch:
            c, layout, s = keys[i]
            changed = targets["floor"][i] != targets["paired"][i]
            rows.append(dict(row=i, condition=c, layout=layout, seed=s, goal=goals[i], family=family,
                             size=len(batch), identical=sum(np.array_equal(x[i], x[j]) for j in batch),
                             stricter_clean=int(changed[:, 2].sum()), stricter=int(changed.sum())))
    return x, targets, sorted(rows, key=lambda r: r["row"])


def train(directory, out):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    x, targets, rows = examples(directory.parent)
    seeds = np.unique([r["seed"] for r in rows])
    rank_fit.check_seeds(seeds)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "departures.tsv", rows)
    np.savez_compressed(out / "training.npz", inputs=x, **targets)
    print(len(rows), "departures,", len({r["family"] for r in rows if r["size"] >= 3}), "groups of 3 or 4,",
          sum(r["stricter_clean"] > 0 for r in rows), "departures with different clean targets", flush=True)
    for name, y in targets.items():
        print(name, flush=True)
        params = rank_fit.parameters(x, y, seeds, methods=("rank",), rank_loss=loss)
        np.savez_compressed(out / f"{name}.npz", **params, objective=name)


class Predictor(family_fit.Predictor):
    def __call__(self, inputs):
        return relative(super().__call__(inputs))


def predictors(root, out):
    models = lane_fit.predictors(root, root / "exp404")
    for name in FITS:
        with np.load(out / f"{name}.npz") as data:
            models[name] = Predictor(data, name, fits=FITS, scoring="rank")
            if name == "local":
                reference = {k: data[k] for k in ("mean", "scale", "seeds")}
            else:
                for k, value in reference.items():
                    np.testing.assert_array_equal(data[k], value)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390, exp403 and exp404 training data")
    parser.add_argument("out", type=Path, help="exp410")
    args = parser.parse_args()
    train(args.directory, args.out)
