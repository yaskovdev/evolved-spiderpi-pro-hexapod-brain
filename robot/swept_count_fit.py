"""Exp448. Count centres on exp416 surveys, sampling the area term but never the positive term."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import body_query_fit, leg_trial

SEEDS = (448, 1448, 2448)
FITS = ("count", "coverage")


def prepare(root, cache):
    from robot import body_query, swept_count as count

    keys, centres = [], []
    for i, (key, history, scan, points, posts) in enumerate(body_query_fit.surveys(root)):
        count.covered(points)
        keys.append(key)
        centres.append(count.cells(posts))
        x = body_query.site_features(history, scan, count.CENTRES)
        if not i:
            raw = np.lib.format.open_memmap(cache / "grid.npy", mode="w+", dtype="f4", shape=(2290, *x.shape))
            totals = np.zeros((2, x.shape[1]))
        raw[i] = x
        totals[0] += x.sum(axis=0)
        totals[1] += (x * x).sum(axis=0)
        if (i + 1) % 256 == 0:
            print(i + 1, "training grids", flush=True)
    if len(keys) != len(raw):
        raise ValueError("incomplete training grid")
    mean, second = totals / (len(keys) * len(count.CENTRES))
    scale = np.sqrt(np.maximum(second - mean**2, .05**2))
    for i in range(0, len(raw), 32):
        raw[i:i + 32] = (raw[i:i + 32] - mean) / scale
    raw.flush()
    indices = np.full((len(keys), max(map(len, centres))), -1, dtype=int)
    for row, ids in zip(indices, centres, strict=True):
        row[:len(ids)] = ids
    np.savez(cache / "training.npz", keys=keys, mean=mean, scale=scale, posts=indices)
    print(len(keys), "training departures,", (indices >= 0).sum(), "in-grid post centres", flush=True)


def objective(uniform, posts, cells):
    # The log rates at the actual posts include repeated indices for shared cells.
    return (cells * uniform.exp().mean(dim=1).sum() - posts.sum()) / len(uniform)


def batches(indices, cells, seed, epochs=40):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(indices))
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            draws = rng.integers(cells, size=(len(batch), 128))
            active = indices[batch]
            row, col = np.nonzero(active >= 0)
            yield batch, draws, batch[row], active[row, col]


def fit(x, ids, seed):
    import torch
    from torch import nn
    from robot import rank_fit

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[2], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    # A grid contains thousands of cells but only a few posts, not one per cell.
    nn.init.constant_(model[-1].bias, np.log((ids >= 0).sum() / (len(ids) * x.shape[1])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for rows, draws, positive, sites in batches(ids, x.shape[1], seed):
        area = torch.from_numpy(x[rows[:, None], draws])
        posts = torch.from_numpy(x[positive, sites])
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(area).squeeze(-1), model(posts), x.shape[1])
        if not torch.isfinite(loss):
            raise ValueError("non-finite count loss")
        loss.backward()
        optimizer.step()
    weights = [p.detach().numpy().astype(float) for p in model.parameters()]
    sample = x[0].copy()
    np.testing.assert_allclose(rank_fit.forward(sample.astype(float), weights),
                               model(torch.from_numpy(sample)).detach().numpy(), atol=5e-5, rtol=1e-5)
    return weights


def columns(method):
    from robot import body_query

    return body_query.columns({"count": "field", "coverage": "blind"}[method])


def train_one(job):
    import torch

    torch.set_num_threads(1)
    cache, out, method = job
    raw = np.load(cache / "grid.npy", mmap_mode="r")
    keep = columns(method)
    with np.load(cache / "training.npz") as z:
        ids = z["posts"]
        result = dict(method=method, keys=z["keys"], mean=z["mean"][keep], scale=z["scale"][keep])
    x = raw if keep.all() else np.ascontiguousarray(raw[:, :, keep])
    for seed in SEEDS:
        for i, weights in enumerate(fit(x, ids, seed)):
            result[f"w{seed}_{i}"] = weights
        print(method, seed, flush=True)
    np.savez_compressed(out / f"{method}.npz", **result)


def predictor(path, method):
    from robot import rank_fit

    keep = columns(method)
    with np.load(path / f"{method}.npz") as z:
        if str(z["method"]) != method:
            raise ValueError("wrong count predictor")
        keys = z["keys"]
        seeds = np.unique(keys[:, 2].astype(int))
        rank_fit.check_seeds(seeds)
        if len(seeds) != 578 or len(np.unique(keys, axis=0)) != len(keys) or len(keys) != 2290:
            raise ValueError("unexpected training departures")
        mean, scale = z["mean"], z["scale"]
        weights = [[z[f"w{seed}_{i}"] for i in range(6)] for seed in SEEDS]

    def predict(x):
        normal = (x[:, keep] - mean) / scale
        return np.mean([np.exp(rank_fit.forward(normal, w)[:, 0]) for w in weights], axis=0)

    return predict


def train(directory, out, workers):
    leg_trial.controller(directory)
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        prepare(directory.parent, Path(tmp))
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train_one, [(Path(tmp), out, name) for name in FITS]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside the exp416 training sources")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    train(args.directory, args.out, args.workers)
