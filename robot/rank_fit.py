"""Exp360. Learn on whole menus of six-leg outcomes, never on a test-room trajectory."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from robot import frozen_sweep_report, leg_trial, rank_trial

METHODS = ("rank", "point", "plan")
SEEDS = (360, 1360, 2360)


def training(out):
    from robot import early_routes, post_pair_report

    groups = rank_trial.index(out, "train")
    histories = post_pair_report.load(out / "histories.npz")
    frozen_sweep_report.join(out, groups, extras=early_routes.PATHS)
    return examples(groups, histories)


def examples(groups, histories):
    from robot import rank_routes

    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("missing or extra training histories")
    x, y, seeds = [], [], []
    for key, history in histories.items():
        g = groups[key]
        s = rank_routes.replay(history)
        if s.original != float(g["spinhold"]["bend"]) or s.goal != int(g["spinhold"]["goal"]):
            raise ValueError("changed training proposal")
        x.append(s.inputs)
        y.append([[1 - int(g[a]["touch"]), int(g[a]["hit"]), int(g[a]["clean"]), int(g[a]["any_load"])]
                  for a in rank_routes.MENU])
        seeds.append(key[-1])
    check_seeds(seeds)
    return np.stack(x), np.array(y), np.array(seeds)


def check_seeds(seeds):
    if not len(seeds) or len(set(seeds)) != len(seeds) or not set(seeds).issubset(rank_trial.SPLITS["train"]):
        raise ValueError("duplicate, empty or non-training population")


def paired_loss(scores, outcomes):
    """A start with many discordant pairs still gets one vote per outcome."""
    i, j = torch.triu_indices(scores.shape[1], scores.shape[1], 1)
    diff = outcomes[:, i] - outcomes[:, j]
    loss = F.softplus(-diff * (scores[:, i] - scores[:, j]))
    n = diff.abs().sum(dim=1)
    return ((loss * diff.abs()).sum(dim=1) / n.clamp_min(1)).mean()


def fit(x, y, seed, *, point=False, epochs=50, rank_loss=paired_loss):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                          nn.Linear(64, y.shape[-1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    features, outcomes = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y))
    objective = F.binary_cross_entropy_with_logits if point else rank_loss
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(features[batch]), outcomes[batch])
            loss.backward()
            optimizer.step()
    weights = [p.detach().numpy().astype(float) for p in model.parameters()]
    np.testing.assert_allclose(forward(x[:8], weights), model(features[:8]).detach().numpy(), atol=5e-5, rtol=1e-5)
    return weights


def forward(x, weights):
    w, a, v, b, u, c = weights
    x = x @ w.T + a
    x = (x * expit(x)) @ v.T + b
    return (x * expit(x)) @ u.T + c


def parameters(x, y, seeds, methods=METHODS, *, rank_loss=paired_loss):
    from robot import rank_routes

    torch.set_num_threads(1)
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(x.std(axis=(0, 1)), .05)
    print(len(x), "departures, starts differing by target:", np.ptp(y, axis=1).sum(axis=0), flush=True)
    data = dict(mean=mean, scale=scale, seeds=seeds, menu=rank_routes.MENU, targets=rank_routes.TARGETS)
    for method in methods:
        design = (x - mean) / scale
        if method == "plan":
            design = design[:, :, :rank_routes.PLAN]
        for seed in SEEDS:
            params = fit(design, y, seed, point=method == "point", rank_loss=rank_loss)
            data.update({f"{method}_{seed}_{i}": v for i, v in enumerate(params)})
            print("fitted", method, seed, flush=True)
    return data


def train(out, path):
    np.savez_compressed(path, **parameters(*training(out)))


class Predictor:
    def __init__(self, data, method):
        from robot import rank_routes

        if method not in METHODS:
            raise ValueError(method)
        check_seeds(data["seeds"])
        np.testing.assert_array_equal(data["menu"], rank_routes.MENU)
        np.testing.assert_array_equal(data["targets"], rank_routes.TARGETS)
        self.mean, self.scale = data["mean"], data["scale"]
        self.method = method
        self.width = rank_routes.PLAN if method == "plan" else len(self.mean)
        self.weights = [[data[f"{method}_{seed}_{i}"] for i in range(6)] for seed in SEEDS]

    def members(self, inputs):
        x = ((inputs - self.mean) / self.scale)[..., :self.width]
        scores = np.stack([forward(x, w) for w in self.weights])
        return expit(scores) if self.method == "point" else scores

    def __call__(self, inputs):
        return self.members(inputs).mean(axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path, help="audited training runs")
    parser.add_argument("path", type=Path, help="output npz with all nine fits")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    train(args.out, args.path)
