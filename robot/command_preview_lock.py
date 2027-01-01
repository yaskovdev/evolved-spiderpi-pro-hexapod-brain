"""Exp452. Rebuild predictions without loading any walk outcomes, then freeze the selectors."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import command_preview as study, command_preview_fit as fit, leg_trial, swept_count_lock
from robot import view_route_fixed, view_route_trial as trial


def predictors(model, keys):
    from robot import branch_learning, rank_routes

    names, bank = [], {}
    for fold, held, training in view_route_fixed.folds():
        expected = [k for k in keys if k[2] in training]
        group = {}
        for method in study.METHODS:
            name = f"{fold}-{method}"
            names.append(name)
            with np.load(model / f"{name}.npz") as z:
                if int(z["fold"]) != fold or str(z["method"]) != method:
                    raise ValueError("wrong fold or method")
                np.testing.assert_array_equal(z["keys"], expected)
                np.testing.assert_array_equal(z["held"], held)
                np.testing.assert_array_equal(z["targets"], rank_routes.TARGETS)
                if np.isin(z["keys"][:, 2].astype(int), held).any():
                    raise ValueError("held draw reached training")
                group[method] = branch_learning.predictor(z)
        for draw in held:
            if draw in bank:
                raise ValueError("overlapping test draws")
            bank[draw] = group
    if bank.keys() != set(trial.SEEDS):
        raise ValueError("missing test draws")
    return bank, names


def lock(data, model, path, verify):
    rows, menus = fit.observations(data)
    bank, names = predictors(model, menus)
    scores, seen = {}, {}
    for r in rows:
        if not r["inputs"]:
            r.update(dict.fromkeys(study.METHODS, ""))
            continue
        key = r["room"], r["layout"], r["seed"]
        x, lengths = menus.pop(key)
        group = bank[key[2]]
        values = np.stack([group[m](study.design(x, m)) for m in study.METHODS])
        np.testing.assert_array_equal(values, seen.setdefault(r["inputs"], values))
        r.update(study.choose(values, lengths))
        scores[key] = values, lengths
    if menus:
        raise ValueError("unmatched forecast")
    payload = swept_count_lock.pack(model, rows, scores, 452, names, study.METHODS)
    if not verify:
        with path.open("xb") as f:
            f.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("changed fits, forecasts or routes")
    print(len(names), "ensembles,", len(scores), "menus,", len(seen), "distinct histories,",
          sha256(payload).hexdigest())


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
