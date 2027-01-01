"""Exp449. Score the frozen path distributions and the choices of each fit and ensemble."""
import argparse
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np

from robot import clear_path as study, leg_trial, swept_count_report as prior
from robot.query_deadline_report import archive

MEMBERS = tuple(f"{m}{s}" for s in study.SEEDS for m in study.METHODS)


def consensus(values, lengths):
    if values.ndim != 3 or values.shape[0] != len(study.SEEDS):
        raise ValueError("incomplete ensemble")
    study.distributions(values)
    return study.choose(values.mean(axis=0), lengths)


def forecasts(lock, expected):
    from robot import body_query

    rows, scores = prior.locked(lock, expected, 449, study.METHODS, consensus)
    with archive(lock, expected) as z:
        with np.load(BytesIO(z.read("exp449/model/histogram.npz"))) as a:
            counts = a["frequencies"]
        if (counts.shape != (study.BINS,) or (counts < 0).any()
                or counts.sum() != 2290 * len(body_query.ROUTES)):
            raise ValueError("different training population")
    for key, row in rows.items():
        if key not in scores:
            row.update(dict.fromkeys(MEMBERS, ""))
            continue
        values, lengths = scores[key]
        for seed, member in zip(study.SEEDS, values, strict=True):
            row.update({f"{m}{seed}": path for m, path in study.choose(member, lengths).items()})
    return rows, scores, counts[0] / counts.sum()


def diagnose(key, row, scores, sites, reach, *, frequency):
    from robot import body_query, swept_count

    members, lengths = scores
    points, expected = body_query.queries(reach)
    np.testing.assert_allclose(lengths, expected, rtol=0., atol=1e-12)
    if sites.shape != (4, 2) or not np.isfinite(sites).all():
        raise ValueError("missing survey")
    truth = swept_count.actual(points, sites)
    clear = truth == 0
    room, layout, seed = key
    info = dict(room=room, layout=layout, seed=seed, available=int(clear.sum()),
                brier_constant=np.square(frequency - clear).mean())
    for method in study.METHODS:
        info["agree_" + method] = int(len({row[f"{method}{s}"] for s in study.SEEDS}) == 1)
    for suffix, values in [("", members.mean(axis=0)), *zip(study.SEEDS, members, strict=True)]:
        histogram, binary, look = study.distributions(values)
        for method, p in (("zero", histogram), ("binary", binary), ("look", look)):
            info[f"brier_{method}{suffix}"] = np.square(p[:, 0] - clear).mean()
        for method in study.METHODS:
            name = f"{method}{suffix}"
            i = body_query.ROUTES.index(row[name])
            info["observed_" + name] = truth[i]
            info["clear_" + name] = int(clear[i])
    return info


def report(data, lock, expected, out, reference):
    rows, scores, frequency = forecasts(lock, expected)
    menus = prior.measure(data, rows, scores, partial(diagnose, frequency=frequency))
    methods = (*study.METHODS, *MEMBERS)
    results = prior.outcomes(data, rows, methods, 448, reference, prior.DEADLINES)
    brier = tuple(m for m in methods if not m.startswith("mean"))
    measures = (("brier", (*brier, "constant")), ("agree", study.METHODS),
                ("observed", methods), ("clear", methods))
    prior.tables(out, rows, menus, results, primary="zero", measures=measures,
                 selected=("retry", "peak", *study.METHODS), seed=449)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("expected", help="published SHA-256 of the pre-outcome lock")
    parser.add_argument("reference", help="published SHA-256 of exp448.zip")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.lock, args.expected, args.out, args.reference)
