"""Exp433. Lock the requests of every held-out walk before looking up their outcomes."""
import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import early_routes, matched_detours as model, post_ambiguity_report as prior, view_route_fixed
from robot.mat_replay import write

ROUTES = tuple(early_routes.PATHS)


def target(key, walks):
    room, layout, seed = key
    side, stream = layout.split("-")
    other = "right" if side == "left" else "left"
    common = walks[key].clean & walks[room, f"{other}-{stream}", seed].clean
    return [route in common for route in ROUTES]


def split(observed, walks, train, held):
    if set(train) & set(held) or set(train) | set(held) != {k[2] for k in walks}:
        raise ValueError("incorrect whole-draw split")
    training = [k for k in observed if k[2] in train]
    testing = [k for k in observed if k[2] in held]
    y = np.array([target(k, walks) for k in training], float)
    scores, count = model.fit(training, [observed[k] for k in training], y, [observed[k] for k in testing])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite prediction")
    return dict(zip(testing, scores, strict=True)), len(training), count


def crossfit(starts, histories):
    walks = {key: prior.approach(g, histories[key[0]]) for key, g in starts.items()}
    observed = {k: model.features(w.clock, w.prefix) for k, w in walks.items() if w.prefix is not None}
    folds, scores, assignments = [], {}, {}
    for fold, held, training in view_route_fixed.folds():
        part, n, matched = split(observed, walks, training, held)
        if assignments.keys() & set(held) or len(training) != 112 or len(held) != 16:
            raise ValueError("repeated or incomplete fold")
        assignments.update(dict.fromkeys(held, fold))
        scores.update(part)
        folds.append(dict(fold=fold, held=",".join(map(str, held)), train=n, matched=matched, test=len(part)))
    if scores.keys() != observed.keys() or assignments.keys() != set(prior.trial.SEEDS):
        raise ValueError("missing held-out walk")
    fixed, seen = {}, {}
    for key, g in starts.items():
        room, layout, seed = key
        ref = g["retry"]
        fold = assignments[seed]
        paths = ("",) * len(model.METHODS)
        if key in scores:
            paths = tuple(ROUTES[i] for i in model.winner(scores[key]))
            tag = fold, ref["inputs"]
            if seen.setdefault(tag, paths) != paths:
                raise ValueError("different requests on identical histories")
        fixed[key] = dict(fold=fold, room=room, layout=layout, seed=seed, schedule=ref["schedule"],
                          departure=ref["departure"], inputs=ref["inputs"], **dict(zip(model.METHODS, paths, strict=True)))
    return fixed, folds, scores, walks


def pack(fixed, folds):
    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as archive:
        for name, rows in (("folds", folds), ("fixed", list(fixed.values()))):
            path = Path(tmp) / (name + ".tsv")
            write(path, rows)
            archive.writestr(ZipInfo("exp433/" + path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return data.getvalue()


def locked(archive, survey, path, *, verify=True):
    starts, histories = prior.load(archive, survey)
    fixed, folds, scores, walks = crossfit(starts, histories)
    data = pack(fixed, folds)
    if not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError("changed held-out requests")
    print(len(folds), "folds,", len(scores), "departures,", len(fixed) - len(scores), "refusals,",
          len(model.METHODS), "methods")
    return starts, fixed, scores, walks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    locked(args.archive, args.survey, args.lock, verify=args.verify)
