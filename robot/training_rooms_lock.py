"""Exp450-451. Verify every training list and reproduce Min before freezing new decisions."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from robot import body_query_fit as fit, flank_hypotheses, leg_trial, path_maps_lock, swept_count_lock
from robot import training_rooms, training_rooms_fit, view_route_trial as trial


def predictors(model, keys, old):
    bank, names = {}, []
    for fold, held, selected in training_rooms_fit.partitions(keys, old):
        group = {}
        for method, indices in selected.items():
            name = f"{fold}-{method}"
            names.append(name)
            expected = (old if method == "distant" else keys)[indices]
            with np.load(model / f"{name}.npz") as z:
                if int(z["fold"]) != fold or str(z["method"]) != method:
                    raise ValueError("wrong training fold or method")
                np.testing.assert_array_equal(z["keys"], expected)
                if np.isin(expected[:, 2].astype(int), held).any():
                    raise ValueError("held draw in training")
                group[method] = fit.ensemble(z)
        for draw in held:
            if draw in bank:
                raise ValueError("overlapping folds")
            bank[draw] = group
    if bank.keys() != set(trial.SEEDS):
        raise ValueError("missing held draws")
    return bank, names


def evaluate(history, group, original, expected, route, study=training_rooms):
    from robot import body_query, rank_routes

    x, lengths = body_query.features(history, rank_routes.replay(history))
    shape = len(lengths), 25
    control = original(x[:, body_query.columns("field")]).reshape(shape)
    np.testing.assert_array_equal(lengths, expected[1])
    np.testing.assert_array_equal(control, expected[0][body_query.FIELDS.index("field")])
    if body_query.select(control, lengths, 0.) != route:
        raise ValueError("changed Min choice")
    values = np.stack([group[m](x[:, study.columns(m)]).reshape(shape) for m in study.FITS])
    return values, lengths, study.choose(values, lengths)


def lock(data, model, path, verify, flanks=False):
    from robot import body_query_report, query_deadline_report, search_drift_lock

    study = flank_hypotheses if flanks else training_rooms
    prior = data / "exp445-fixed.zip"
    with query_deadline_report.archive(prior, search_drift_lock.REFERENCE) as z:
        with np.load(BytesIO(z.read("exp445/model/field.npz"))) as a:
            old, original = a["keys"], fit.ensemble(a)
    fixed, scores = body_query_report.forecast(prior)
    bank, names = predictors(model, np.asarray(list(scores)), None if flanks else old)
    rows, forecasts, seen = [], {}, {}
    for key, schedule, history in path_maps_lock.approaches(data / "exp429.zip", data / "exp429-offers.zip"):
        ref = fixed.pop(key)
        stamp = "" if history is None else trial.fingerprint(history)
        if ref["schedule"] != schedule or ref["inputs"] != stamp:
            raise ValueError("different search history")
        row = {k: ref[k] for k in ("room", "layout", "seed", "schedule", "departure", "inputs")}
        if history is None:
            row.update(dict.fromkeys(study.METHODS, ""))
        else:
            values, lengths, choices = evaluate(history, bank[key[2]], original, scores.pop(key), ref["min"], study)
            np.testing.assert_array_equal(values, seen.setdefault(stamp, values))
            forecasts[key] = values, lengths
            row.update(choices)
        rows.append(row)
    if fixed or scores or len(forecasts) != 882 or len(seen) != 786:
        raise ValueError("changed population")
    payload = swept_count_lock.pack(model, rows, forecasts, 451 if flanks else 450, names, study.METHODS,
                                    predictors=study.FITS if flanks else None)
    if not verify:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("changed out-of-fold forecasts")
    print(len(names), "ensembles,", len(forecasts), "menus,", len(seen), "distinct histories,",
          sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--flanks", action="store_true", help="exp451 conditional maps and paired decisions")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    lock(args.data, args.model, args.lock, args.verify, args.flanks)
