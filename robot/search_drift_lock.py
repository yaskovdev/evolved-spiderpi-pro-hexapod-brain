"""Exp446. Fit on exp416 endpoints, then freeze the registration and first route before scoring."""
import argparse
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import body_query_fit as fit, leg_trial, path_maps_lock, search_drift as drift, view_route_trial as trial

REFERENCE = "27ed4e2c750366f5388b34a78ec9030def3ad3a41c6bd6478c3b3e9b777f19c7"


def train(root, out):
    out.mkdir(parents=True, exist_ok=False)
    weights = drift.calibration(root)
    np.savez(out / "drift.npz", **weights)
    register = partial(drift.register, method="plus", weights=weights)
    with TemporaryDirectory(dir=out) as tmp:
        fit.prepare(root, Path(tmp), register=register, sources=("field",))
        fit.train_one((Path(tmp), out, "field"))


def evaluate(history, weights, original, refit):
    from robot import body_query as query, rank_routes

    scan = rank_routes.replay(history)
    risks, tracks = [], []
    for method in drift.METHODS[:-1]:
        sample = drift.register(history, method, weights) if method in drift.TERMS else history
        xy = sample[0][:, :2]
        tracks.append(np.zeros_like(xy) if method == "yaw" else xy)
        features, lengths = query.features(sample, scan, yaw_only=method == "yaw")
        x = features[:, query.columns("field")]
        risks.append(original(x))
        if method == "plus":
            risks.append(refit(x))
    risks = np.stack(risks).reshape(len(drift.METHODS), len(query.ROUTES), 25)
    if not ((risks >= 0.) & (risks <= 1.)).all():
        raise ValueError("invalid occupancy forecast")
    choices = {m: query.select(p, lengths) for m, p in zip(drift.METHODS, risks, strict=True)}
    return choices, risks, np.stack(tracks, axis=1)


def pack(model, rows, forecasts, tracks):
    from robot import body_query as query
    from robot.mat_replay import write

    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as z:
        def store(name, content):
            z.writestr(ZipInfo("exp446/" + name), content, compress_type=ZIP_DEFLATED)

        for name in ("drift.npz", "field.npz"):
            store("model/" + name, (model / name).read_bytes())
        path = Path(tmp) / "fixed.tsv"
        write(path, rows)
        store("fixed.tsv", path.read_bytes())
        buf = BytesIO()
        np.savez(buf, keys=list(forecasts), routes=query.ROUTES, methods=drift.METHODS,
                 risks=np.stack(list(forecasts.values())), xy=np.concatenate(tracks),
                 ends=np.cumsum(list(map(len, tracks))))
        store("forecasts.npz", buf.getvalue())
    return data.getvalue()


def lock(data, model, path, verify):
    from robot import body_query as query, body_query_report

    prior = data / "exp445-fixed.zip"
    if sha256(prior.read_bytes()).hexdigest() != REFERENCE:
        raise ValueError("expected published exp445 lock")
    with ZipFile(prior) as z, TemporaryDirectory() as tmp:
        (Path(tmp) / "field.npz").write_bytes(z.read("exp445/model/field.npz"))
        original = fit.predictor(Path(tmp), "field")
    fixed, scores = body_query_report.forecast(prior)
    refit = fit.predictor(model, "field")
    with np.load(model / "drift.npz") as a:
        weights = dict(a)
    rows, forecasts, tracks, seen = [], {}, [], {}
    for key, schedule, history in path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip"):
        old = fixed.pop(key)
        stamp = "" if history is None else trial.fingerprint(history)
        if old["schedule"] != schedule or old["inputs"] != stamp:
            raise ValueError("different search history")
        row = {k: old[k] for k in ("room", "layout", "seed", "schedule", "departure", "inputs")}
        if history is None:
            row.update(dict.fromkeys(drift.METHODS, ""))
        else:
            choices, risks, positions = evaluate(history, weights, original, refit)
            for i, m in enumerate(("field", "yaw")):
                np.testing.assert_array_equal(risks[i], scores[key][0][query.FIELDS.index(m)])
                if choices[m] != old[m]:
                    raise ValueError("different exp445 control")
            if seen.setdefault(stamp, choices) != choices:
                raise ValueError("inconsistent choices for the same history")
            forecasts[key] = risks
            tracks.append(positions)
            row.update(choices)
        rows.append(row)
        if len(rows) % 128 == 0:
            print(len(rows), "starts,", len(forecasts), "departures", flush=True)
    if fixed or scores.keys() != forecasts.keys() or len(seen) != 786 or sum(map(len, tracks)) != 98417:
        raise ValueError("different test population")
    payload = pack(model, rows, forecasts, tracks)
    if not verify:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("different forecasts or routes")
    print(len(seen), "distinct histories,", len(forecasts) * len(drift.METHODS), "choices,", sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.data and args.lock:
        lock(args.data, args.model, args.lock, args.verify)
    elif args.data or args.lock or args.verify:
        parser.error("locking requires both --data and --lock")
    else:
        train(args.directory.parent, args.model)
