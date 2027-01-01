"""Exp450. Measure out-of-fold point forecasts and both six-leg endings, including whole-room contrasts."""
import argparse
from pathlib import Path

import numpy as np

from robot import body_query_fit, leg_trial, swept_count_report as prior, training_rooms as study, view_route_trial

REFERENCE = "028ec5b55d9a4229d0393d00513b89cd65537643c14ee3ba38c014dd2f056e0a"


def diagnose(key, row, scores, sites, reach):
    from robot import body_query

    predicted, lengths = scores
    points, expected = body_query.queries(reach)
    np.testing.assert_allclose(lengths, expected, atol=1e-12, rtol=0.)
    if sites.shape != (4, 2) or not np.isfinite(sites).all():
        raise ValueError("missing survey")
    truth = body_query_fit.occupied(points, sites).reshape(points.shape[:2])
    clear = ~truth.any(axis=1)
    room, layout, seed = key
    info = dict(room=room, layout=layout, seed=seed, occupied=truth.sum(), available=clear.sum())
    for method, values in zip(study.METHODS, predicted, strict=True):
        info["brier_" + method] = np.square(values - truth).mean()
        info["clear_" + method] = int(clear[body_query.ROUTES.index(row[method])])
    return info


def report(data, lock, expected, out):
    rows, scores = prior.locked(lock, expected, 450, study.METHODS, study.choose)
    menus = prior.measure(data, rows, scores, diagnose)
    results = prior.outcomes(data, rows, study.METHODS, 449, REFERENCE, prior.DEADLINES)
    for group in (menus, results[0]):
        for room in view_route_trial.ROOMS:
            group["all", room] = group["native", room] + group["block", room]
    measures = (("brier", study.METHODS), ("clear", study.METHODS))
    prior.tables(out, rows, menus, results, primary="mixed", measures=measures,
                 selected=("retry", "min", "peak", *study.METHODS), seed=450)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("expected", help="published SHA-256 of the pre-outcome lock")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.lock, args.expected, args.out)
