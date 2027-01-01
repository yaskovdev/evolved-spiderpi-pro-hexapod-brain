"""Exp448 and exp449. Freeze models, forecasts and decisions from delivered observations alone."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import leg_trial, path_maps_lock, view_route_trial as trial


def decisions(prefixes, predictors, study):
    rows, scores, seen = [], {}, {}
    for key, schedule, history in prefixes:
        room, layout, seed = key
        row = dict(room=room, layout=layout, seed=seed, schedule=schedule, departure="", inputs="")
        if history is None:
            row.update(dict.fromkeys(study.METHODS, ""))
        else:
            stamp = trial.fingerprint(history)
            values, lengths, choices = study.evaluate(history, predictors)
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


def pack(model, rows, scores, number, fits, methods, *, predictors=None):
    from robot import body_query
    from robot.mat_replay import write

    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as z:
        def store(name, content):
            z.writestr(ZipInfo(f"exp{number}/" + name), content, compress_type=ZIP_DEFLATED)

        for name in fits:
            store(f"model/{name}.npz", (model / f"{name}.npz").read_bytes())
        path = Path(tmp) / "fixed.tsv"
        write(path, rows)
        store("fixed.tsv", path.read_bytes())
        buf = BytesIO()
        values, lengths = zip(*scores.values(), strict=True)
        axes = {} if predictors is None else {"predictors": predictors}
        np.savez(buf, keys=list(scores), routes=body_query.ROUTES, methods=methods,
                 scores=values, lengths=lengths, **axes)
        store("forecasts.npz", buf.getvalue())
    return data.getvalue()


def lock(data, model, path, verify, distribution=False):
    if distribution:
        from robot import clear_path as study, clear_path_fit as fit
        number, names = 449, study.FITS
    else:
        from robot import swept_count as study, swept_count_fit as fit
        number, names = 448, fit.FITS
    predictors = [fit.predictor(model, name) for name in names]
    prefixes = path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip")
    rows, scores = decisions(prefixes, predictors, study)
    payload = pack(model, rows, scores, number, names, study.METHODS)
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
    parser.add_argument("--distribution", action="store_true", help="exp449 per-member probability distributions")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    lock(args.data, args.model, args.lock, args.verify, args.distribution)
