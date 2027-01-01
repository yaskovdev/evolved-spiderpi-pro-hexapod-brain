"""Exp450-451. Refit Min on whole-draw splits before looking at any walk outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import body_query_fit as fit, flank_hypotheses, leg_trial, path_maps_lock, training_rooms, view_route_fixed

EPOCH = 2290


def recent(data):
    from robot import approach_deadline_report as clocks, body_query, query_deadline_report, rank_routes

    with query_deadline_report.archive(data / "exp443.zip", clocks.REFERENCE) as z:
        with np.load(BytesIO(z.read("exp443/main/survey.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], body_query.ROUTES)
            survey = zip(a["keys"], a["sites"], a["reaches"], strict=True)
    prefixes = path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip")
    departures = ((key, h) for key, _, h in prefixes if h is not None)
    for (key, history), (label, sites, reach) in zip(departures, survey, strict=True):
        scan = rank_routes.replay(history)
        np.testing.assert_array_equal(label, list(map(str, key)))
        np.testing.assert_allclose(reach, scan.distance[0], atol=1e-12, rtol=0.)
        points, _ = body_query.queries(scan.distance[0])
        yield key, history, scan, fit.occupied(points, sites)


def prepare(cache, source, rows, count):
    from robot import body_query

    keys, labels, moments = [], [], []
    for i, (key, history, scan, y) in enumerate(rows):
        x, _ = body_query.features(history, scan)
        if not i:
            raw = np.lib.format.open_memmap(cache / f"{source}.npy", mode="w+", dtype="f4", shape=(count, *x.shape))
        raw[i] = x
        keys.append(key)
        labels.append(y)
        moments.append((x.sum(axis=0), (x * x).sum(axis=0)))
    if len(keys) != count or len(set(keys)) != count:
        raise ValueError("unexpected or duplicate training departures")
    raw.flush()
    np.savez(cache / f"{source}.npz", keys=keys, labels=labels, moments=moments)
    print(source, len(keys), "departures", flush=True)
    return np.asarray(keys)


def scaling(moments, indices, points):
    # Compute both moments on the selected histories, before cycling the list to Min's epoch size.
    mean, second = moments[indices].sum(axis=0) / (len(indices) * points)
    return mean, np.sqrt(np.maximum(second - mean**2, .05**2))


def partitions(keys, old):
    for fold, held, training in view_route_fixed.folds():
        if old is None:
            samples = flank_hypotheses.samples(fold, training, keys)
        else:
            samples = training_rooms.samples(fold, held, keys, old)
        yield fold, held, samples


def train_one(job):
    import torch

    torch.set_num_threads(1)
    cache, out, fold, method, indices, keep = job
    source = "old" if method == "distant" else "recent"
    raw = np.load(cache / f"{source}.npy", mmap_mode="r")
    with np.load(cache / f"{source}.npz") as z:
        y = z["labels"][indices].astype("f4")
        mean, scale = (v[keep] for v in scaling(z["moments"], indices, raw.shape[1]))
        result = dict(fold=fold, method=method, keys=z["keys"][indices], mean=mean, scale=scale)
    x = np.empty((*y.shape, keep.sum()), dtype="f4")
    for i in range(0, len(x), 64):
        batch = slice(i, i + 64)
        x[batch] = (raw[indices[batch]][:, :, keep] - mean) / scale
    for seed in fit.SEEDS:
        for i, w in enumerate(fit.fit(x, y, seed, epoch_size=EPOCH)):
            result[f"w{seed}_{i}"] = w
    np.savez_compressed(out / f"{fold}-{method}.npz", **result)
    print(fold, method, len(indices), "training departures", flush=True)


def train(directory, data, out, workers, flanks=False):
    leg_trial.controller(directory)
    study = flank_hypotheses if flanks else training_rooms
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        cache = Path(tmp)
        keys = prepare(cache, "recent", recent(data), 882)
        old = None if flanks else prepare(cache, "old", fit.training(directory.parent), EPOCH)
        jobs = [(cache, out, fold, method, indices, study.columns(method))
                for fold, _, samples in partitions(keys, old) for method, indices in samples.items()]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train_one, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--flanks", action="store_true", help="exp451 real, shuffled and no-return flank pairs")
    args = parser.parse_args()
    train(args.directory, args.data, args.out, args.workers, args.flanks)
