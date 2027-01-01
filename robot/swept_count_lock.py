"""Exp448. Freeze count models, path scores and decisions from delivered observations alone."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import leg_trial, path_maps_lock, swept_count_fit as fit, view_route_trial as trial


def decisions(prefixes, predictors):
    from robot import swept_count as count

    rows, scores, seen = [], {}, {}
    for key, schedule, history in prefixes:
        room, layout, seed = key
        row = dict(room=room, layout=layout, seed=seed, schedule=schedule, departure="", inputs="")
        if history is None:
            row.update(dict.fromkeys(count.METHODS, ""))
        else:
            stamp = trial.fingerprint(history)
            values, lengths, choices = count.evaluate(history, predictors)
            row.update(departure=len(history[-1]), inputs=stamp, **choices)
            scores[key] = values, lengths
            first = seen.setdefault(stamp, key)
            if first != key:
                for a, b in zip(scores[first], scores[key], strict=True):
                    np.testing.assert_array_equal(a, b)
        rows.append(row)
        if len(rows) % 128 == 0:
            print(len(rows), "starts,", len(scores), "departures", flush=True)
    if len(rows) != 1024 or len(scores) != 882 or len(seen) != 786:
        raise ValueError("unexpected test histories")
    return rows, scores


def pack(model, rows, scores):
    from robot import body_query, swept_count as count
    from robot.mat_replay import write

    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as z:
        def store(name, content):
            z.writestr(ZipInfo("exp448/" + name), content, compress_type=ZIP_DEFLATED)

        for name in fit.FITS:
            store(f"model/{name}.npz", (model / f"{name}.npz").read_bytes())
        path = Path(tmp) / "fixed.tsv"
        write(path, rows)
        store("fixed.tsv", path.read_bytes())
        buf = BytesIO()
        values, lengths = zip(*scores.values(), strict=True)
        np.savez(buf, keys=list(scores), routes=body_query.ROUTES, methods=count.METHODS,
                 scores=values, lengths=lengths)
        store("forecasts.npz", buf.getvalue())
    return data.getvalue()


def lock(data, model, path, verify):
    predictors = [fit.predictor(model, name) for name in fit.FITS]
    prefixes = path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip")
    rows, scores = decisions(prefixes, predictors)
    payload = pack(model, rows, scores)
    if not verify:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("changed models, forecasts or choices")
    print(len(scores), "menus,", sha256(payload).hexdigest())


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
