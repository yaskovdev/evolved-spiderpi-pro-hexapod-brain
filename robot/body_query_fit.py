"""Exp445. Training supervision is a local footprint at departure, never a route result."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit

from robot import leg_trial

SEEDS = (445, 1445, 2445)


def occupied(points, sites):
    return cdist(points.reshape(-1, 2), sites).min(axis=1) <= .305


def surveys(root):
    from robot import body_query, guard_report, path_correction, post_pair_report, rank_fit, rank_routes
    from robot import region_report, settle_trial, swept_clearance

    rows = guard_report.read(root / "exp410/departures.tsv")
    keys = [region_report.key(r) for r in rows]
    seeds = np.unique([k[2] for k in keys])
    rank_fit.check_seeds(seeds)
    if len(keys) != 2290 or len(set(keys)) != len(keys) or len(seeds) != 578:
        raise ValueError("expected exp416 training departures")
    with np.load(root / "exp416/labels.npz") as z:
        np.testing.assert_array_equal(z["keys"], keys)
        np.testing.assert_array_equal(z["menu"], rank_routes.MENU)
        poses, gaps = z["q"], z["gaps"]
    histories = {}
    for source in ("exp390", "exp403", "exp404"):
        batch = post_pair_report.load(root / source / "train/histories.npz")
        if histories.keys() & batch.keys():
            raise ValueError("overlapping training histories")
        histories.update(batch)
    placements = {region_report.key(r): json.loads(r["posts"])
                  for r in guard_report.read(root / "exp404/train/placements.tsv")}
    for key, q, expected in zip(keys, poses, gaps, strict=True):
        history = histories[key]
        scan = rank_routes.replay(history)
        yaw = math.radians(settle_trial.heading(q)) + scan.axis[0] - history[0][-1, 2]
        sites = (np.asarray(placements[key]) - q[:2]) @ path_correction.axes(yaw)
        points, _ = body_query.queries(scan.distance[0])
        original = swept_clearance.line(scan.distance[0], scan.original, scan.original / 2, np.eye(2))
        check = [swept_clearance.line_gap(sites, line) - .025 for line in (original, *points[:, ::8])]
        np.testing.assert_allclose(check, expected, atol=1e-12, rtol=0.)
        yield key, history, scan, points, sites


def training(root, target=occupied):
    for key, history, scan, points, sites in surveys(root):
        yield key, history, scan, target(points, sites)


def prepare(root, cache, *, sources=("field", "sweep"), register=None, target=occupied):
    from robot import body_query

    arrays, totals = {}, {}
    keys, labels = [], []
    for i, (key, history, scan, y) in enumerate(training(root, target)):
        keys.append(key)
        labels.append(y)
        if register is not None:
            history = register(history)
        for name in sources:
            x, _ = body_query.features(history, scan, sweep=name == "sweep")
            if not i:
                arrays[name] = np.lib.format.open_memmap(cache / f"{name}.npy", mode="w+", dtype="f4",
                                                         shape=(2290, *x.shape))
                totals[name] = np.zeros((2, x.shape[1]))
            arrays[name][i] = x
            totals[name][0] += x.sum(axis=0)
            totals[name][1] += (x * x).sum(axis=0)
        if (i + 1) % 256 == 0:
            print(i + 1, "training histories matched", flush=True)
    queries = len(keys) * x.shape[0]
    print(len(keys), "departures,", queries, "training queries", flush=True)
    for name, data in arrays.items():
        data.flush()
        mean, second = totals[name] / queries
        scale = np.sqrt(np.maximum(second - mean**2, .05**2))
        np.savez(cache / f"{name}.npz", mean=mean, scale=scale, keys=keys, labels=labels)


def fit(x, y, seed, *, epoch_size=None):
    import torch
    from torch import nn
    from robot import rank_fit

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(30):
        order = rng.permutation(epoch_size or len(x)) % len(x)
        for i in range(0, len(order), 64):
            rows = order[i:i + 64, None]
            points = rng.integers(x.shape[1], size=(len(rows), 64))
            inputs = torch.from_numpy(x[rows, points])
            target = torch.from_numpy(y[rows, points])
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(inputs).squeeze(-1), target)
            loss.backward()
            optimizer.step()
    weights = [p.detach().numpy().astype(float) for p in model.parameters()]
    np.testing.assert_allclose(rank_fit.forward(x[0].astype(float), weights),
                               model(torch.from_numpy(x[0])).detach().numpy(), atol=5e-5, rtol=1e-5)
    return weights


def train_one(job):
    import torch
    from robot import body_query

    torch.set_num_threads(1)
    cache, out, method = job
    source = "sweep" if method == "sweep" else "field"
    keep = body_query.columns(method)
    raw = np.load(cache / f"{source}.npy", mmap_mode="r")
    with np.load(cache / f"{source}.npz") as z:
        y = z["labels"].astype("f4")
        mean, scale = z["mean"][keep], z["scale"][keep]
        result = dict(keys=z["keys"], method=method, mean=mean, scale=scale)
    x = np.empty((*y.shape, keep.sum()), dtype="f4")
    for i in range(0, len(x), 64):
        batch = slice(i, i + 64)
        x[batch] = (raw[batch, :, keep] - mean) / scale
    for seed in SEEDS:
        for i, weights in enumerate(fit(x, y, seed)):
            result[f"w{seed}_{i}"] = weights
        print(method, seed, flush=True)
    np.savez_compressed(out / f"{method}.npz", **result)


def predictor(path, name):
    from robot import rank_fit

    with np.load(path / f"{name}.npz") as z:
        if str(z["method"]) != name:
            raise ValueError("wrong query predictor")
        rank_fit.check_seeds(np.unique(z["keys"][:, 2].astype(int)))
        return ensemble(z)


def ensemble(z):
    from robot import rank_fit

    mean, scale = z["mean"], z["scale"]
    weights = [[z[f"w{seed}_{i}"] for i in range(6)] for seed in SEEDS]

    def predict(x):
        normal = (x - mean) / scale
        return np.mean([expit(rank_fit.forward(normal, w)) for w in weights], axis=0)

    return predict


def train(directory, out, workers):
    leg_trial.controller(directory)
    from robot import body_query

    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        prepare(directory.parent, Path(tmp))
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train_one, [(Path(tmp), out, name) for name in body_query.FITS]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390, 403, 404, 410 and 416")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    train(args.directory, args.out, args.workers)
