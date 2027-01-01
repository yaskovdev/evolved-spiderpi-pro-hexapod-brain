"""Exp445. Freeze point forecasts and choices from delivered Retry prefixes alone."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import body_query_fit, leg_trial, path_maps_lock, view_route_trial as trial


def decide(prefixes, predictors):
    from robot import body_query as query

    rows, scores, seen = [], {}, {}
    for key, schedule, prefix in prefixes:
        room, layout, seed = key
        row = dict(room=room, layout=layout, seed=seed, schedule=schedule, departure="", inputs="")
        if prefix is None:
            row.update(dict.fromkeys(query.METHODS, ""))
        else:
            stamp = trial.fingerprint(prefix)
            risks, lengths, choices = query.evaluate(prefix, predictors)
            if risks.shape != (len(query.FIELDS), len(query.ROUTES), 25) or not ((risks >= 0) & (risks <= 1)).all():
                raise ValueError("missing or invalid point forecasts")
            if seen.setdefault(stamp, choices) != choices:
                raise ValueError("different choices on identical histories")
            row.update(departure=len(prefix[-1]), inputs=stamp, **choices)
            scores[key] = risks, lengths
        rows.append(row)
        if len(rows) % 128 == 0:
            print(len(rows), "starts,", len(scores), "departures", flush=True)
    print(len(seen), "distinct histories,", len(scores) * len(query.METHODS), "choices")
    return rows, scores


def pack(model, rows, scores):
    from robot import body_query as query
    from robot.mat_replay import write

    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as z:
        def store(name, content):
            z.writestr(ZipInfo("exp445/" + name), content, compress_type=ZIP_DEFLATED)

        for m in query.FITS:
            store(f"model/{m}.npz", (model / f"{m}.npz").read_bytes())
        path = Path(tmp) / "fixed.tsv"
        write(path, rows)
        store("fixed.tsv", path.read_bytes())
        values = BytesIO()
        risks, lengths = zip(*scores.values(), strict=True)
        np.savez(values, keys=list(scores), routes=query.ROUTES, fields=query.FIELDS, risks=risks, lengths=lengths)
        store("forecasts.npz", values.getvalue())
    return data.getvalue()


def lock(data, model, path, verify):
    from robot import body_query as query

    predictors = {m: body_query_fit.predictor(model, m) for m in query.FITS}
    histories = path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip")
    rows, scores = decide(histories, predictors)
    if len(rows) != 1024 or len(scores) != 882:
        raise ValueError("wrong start or departure count")
    payload = pack(model, rows, scores)
    if not verify:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("changed predictors, choices or forecasts")
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    lock(args.data, args.model, args.lock, args.verify)
