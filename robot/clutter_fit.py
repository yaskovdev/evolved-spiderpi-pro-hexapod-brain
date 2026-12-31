"""Exp390. Refit Rank, substituting one complete training scene per draw, never mixing its paths."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from robot import clutter_trial as trial, early_report, frozen_sweep_report, leg_trial, rank_fit, rank_trial


def load(source, original, *, schedule=trial.keys, draw=trial.draw):
    from robot import post_pair_report

    groups = (rank_trial.index(source, "train") if original else
              early_report.index(source, schedule=schedule, draw=draw))
    frozen_sweep_report.join(source, groups, extras=())
    histories = post_pair_report.load(source / "histories.npz")
    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("wrong training departures")
    return groups, histories


def select(arm, groups, histories):
    selected = {k: groups[k] for k in trial.keys(arm)}
    if [k[2] for k in selected] != list(rank_trial.SPLITS["train"]):
        raise ValueError("not one scene per training draw")
    return selected, {k: histories[k] for k in selected if k in histories}


def fit(root, arm, groups, histories):
    print(arm, flush=True)
    x, y, seeds = rank_fit.examples(*select(arm, groups, histories))
    data = rank_fit.parameters(x, y, seeds, methods=("rank",))
    if arm == "rank":
        with np.load(root / "exp360/models.npz") as old:
            for k, v in data.items():
                np.testing.assert_array_equal(v, old[k], err_msg=k)
            ref = rank_fit.Predictor(old, "rank")
        model = rank_fit.Predictor(data, "rank")
        for inputs in x:
            np.testing.assert_array_equal(model(inputs), ref(inputs))
        print("All original parameters and departure scores reproduced", flush=True)
    np.savez_compressed(root / f"exp390/{arm}.npz", **data, arm=arm,
                        variants=[trial.variant(int(seed), arm) for seed in seeds])


def train(directory, original_only):
    leg_trial.controller(directory)
    root = directory.parent
    (root / "exp390").mkdir(exist_ok=True)
    groups, histories = load(root / "exp360/train", True)
    fit(root, "rank", groups, histories)
    if not original_only:
        extra, scans = load(root / "exp390/train", False)
        groups.update(extra)
        histories.update(scans)
        for arm in trial.FITS[1:]:
            fit(root, arm, groups, histories)


@lru_cache(maxsize=1)
def predictors(root):
    models = {}
    for arm in trial.FITS:
        with np.load(root / f"exp390/{arm}.npz") as z:
            if str(z["arm"]) != arm:
                raise ValueError("different training intervention")
            np.testing.assert_array_equal(z["variants"], [trial.variant(int(s), arm) for s in z["seeds"]])
            models[arm] = rank_fit.Predictor(z, "rank")
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360 and exp390")
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    train(args.directory, args.original_only)
