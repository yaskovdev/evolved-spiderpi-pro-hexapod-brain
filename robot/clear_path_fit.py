"""Exp449. Pool local measurements and learn one count distribution per candidate path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from robot import body_query_fit, clear_path as study, leg_trial


class Model(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.path = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, classes))

    def forward(self, x):
        h = self.local(x)
        return self.path(torch.cat((h.mean(dim=-2), h.amax(dim=-2)), dim=-1))


def fit(x, counts, seed, *, binary):
    torch.manual_seed(seed)
    model = Model(x.shape[-1], 2 if binary else study.BINS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    inputs = torch.from_numpy(x)
    y = torch.from_numpy(counts.clip(max=1) if binary else counts)
    rng = np.random.default_rng(seed)
    for _ in range(30):
        order = rng.permutation(len(x))
        for i in range(0, len(x), 64):
            rows = order[i:i + 64]
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs[rows])
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[rows].flatten())
            if not torch.isfinite(loss):
                raise ValueError("non-finite path loss")
            loss.backward()
            optimizer.step()
    weights = [p.detach().numpy().astype(float) for p in model.parameters()]
    np.testing.assert_allclose(study.probabilities(x[:4].astype(float), weights),
                               model(inputs[:4]).softmax(-1).detach().numpy(), rtol=1e-5, atol=5e-6)
    return weights


def columns(method):
    from robot import body_query

    if method not in study.FITS:
        raise ValueError("unknown distribution model")
    return body_query.columns("blind" if method == "look" else "field")


def train_one(job):
    from robot import body_query

    torch.set_num_threads(1)
    cache, out, method = job
    keep = columns(method)
    with np.load(cache / "field.npz") as z:
        counts = z["labels"]
        if (counts.shape != (2290, len(body_query.ROUTES)) or counts.min() < 0 or counts.max() >= study.BINS):
            raise ValueError("training count outside support")
        mean, scale = z["mean"][keep], z["scale"][keep]
        result = dict(keys=z["keys"], method=method, mean=mean, scale=scale,
                      frequencies=np.bincount(counts.ravel(), minlength=study.BINS))
    raw = np.load(cache / "field.npy", mmap_mode="r")
    x = np.empty((*raw.shape[:2], keep.sum()), dtype="f4")
    for i in range(0, len(raw), 64):
        batch = slice(i, i + 64)
        x[batch] = (raw[batch, :, keep] - mean) / scale
    x = x.reshape(*counts.shape, 25, -1)
    for seed in study.SEEDS:
        for i, weights in enumerate(fit(x, counts, seed, binary=method == "binary")):
            result[f"w{seed}_{i}"] = weights
        print(method, seed, flush=True)
    np.savez_compressed(out / f"{method}.npz", **result)


def predictor(model, method):
    from robot import rank_fit

    keep = columns(method)
    with np.load(model / f"{method}.npz") as z:
        keys = z["keys"]
        seeds = np.unique(keys[:, 2].astype(int))
        rank_fit.check_seeds(seeds)
        if (str(z["method"]) != method or len(seeds) != 578 or len(keys) != 2290
                or len(np.unique(keys, axis=0)) != len(keys)):
            raise ValueError("different model or training population")
        mean, scale = z["mean"], z["scale"]
        models = [[z[f"w{seed}_{i}"] for i in range(8)] for seed in study.SEEDS]

    def predict(x):
        inputs = (x[..., keep] - mean) / scale
        return np.stack([study.probabilities(inputs, w) for w in models])

    return predict


def train(directory, out, workers):
    leg_trial.controller(directory)
    from robot import swept_count

    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        body_query_fit.prepare(directory.parent, Path(tmp), sources=("field",), target=swept_count.actual)
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train_one, [(Path(tmp), out, name) for name in study.FITS]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    train(args.directory, args.out, args.workers)
