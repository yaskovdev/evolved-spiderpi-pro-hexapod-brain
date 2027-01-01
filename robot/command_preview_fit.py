"""Exp452. Fit Finish forecasts on the other seven folds of complete approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import Path as ZipPath

import numpy as np

from robot import approach_deadline_report as clocks, command_preview as study, leg_trial, path_maps_lock
from robot import post_ambiguity_report, query_deadline_report, view_route_fixed, view_route_trial as trial


def targets(data):
    from robot import body_query, branch_learning

    starts, _ = post_ambiguity_report.load(data / "exp429.zip", data / "exp429-offers.zip")
    with query_deadline_report.archive(data / "exp444.zip", query_deadline_report.EXTENDED) as z:
        extended = clocks.read([ZipPath(z, "exp444/main/extended.tsv")], "request")
    labels = {}
    for key, case in starts.items():
        ref = case["retry"]
        walks = {a: clocks.alternatives(r, extended.pop((*key, a), None))["finish"]
                 for a, r in clocks.study.requests(case)}
        if ref["departure"]:
            menu = [walks[f"{ref['schedule']}:{route}"] for route in body_query.ROUTES]
            labels[key] = ref["schedule"], ref["inputs"], branch_learning.targets(menu)
    if extended or len(labels) != 882:
        raise ValueError("unmatched continuation or incomplete training menus")
    return labels


def observations(data):
    rows, menus = [], {}
    prefixes = path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip")
    for key, schedule, history in prefixes:
        room, layout, seed = key
        row = dict(room=room, layout=layout, seed=seed, schedule=schedule, departure="", inputs="")
        if history is not None:
            row.update(departure=len(history[-1]), inputs=trial.fingerprint(history))
            menus[key] = study.features(history)
        rows.append(row)
    if len(rows) != 1024 or len(menus) != 882 or len({r["inputs"] for r in rows if r["inputs"]}) != 786:
        raise ValueError("unexpected departure population")
    return rows, menus


def fit_fold(job):
    import torch
    from robot import branch_learning, rank_routes

    torch.set_num_threads(1)
    cache, out, fold, held, training = job
    keys = np.load(cache / "keys.npy")
    use = np.isin(keys[:, 2].astype(int), training)
    if not use.any() or not np.array_equal(~use, np.isin(keys[:, 2].astype(int), held)):
        raise ValueError("invalid whole-draw split")
    x, y = (np.load(cache / f"{k}.npy", mmap_mode="r")[use] for k in ("features", "labels"))
    for method in study.METHODS:
        params = branch_learning.fit(study.design(x, method), y)
        np.savez_compressed(out / f"{fold}-{method}.npz", fold=fold, method=method, keys=keys[use],
                            held=held, targets=rank_routes.TARGETS, **params)
    print(fold, len(x), "training departures,", (~use).sum(), "held out", flush=True)


def train(data, out, workers):
    rows, menus = observations(data)
    labels = targets(data)
    if menus.keys() != labels.keys():
        raise ValueError("different training menus")
    for r in rows:
        if r["inputs"] and labels[r["room"], r["layout"], r["seed"]][:2] != (r["schedule"], r["inputs"]):
            raise ValueError("outcome from a different departure")
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        cache = Path(tmp)
        np.save(cache / "keys.npy", list(menus))
        np.save(cache / "features.npy", [x for x, _ in menus.values()])
        np.save(cache / "labels.npy", [labels[k][-1] for k in menus])
        jobs = [(cache, out, *split) for split in view_route_fixed.folds()]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(fit_fold, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    train(args.data, args.out, args.workers)
