"""Exp352. Write forecasts from the departure scans and empty-floor calibration, before loading any results."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial


def predict(directory, scans, out):
    leg_trial.controller(directory)
    from robot import cause_report, envelope_audit, envelope_route as route, mirror_route, route_menu
    from robot.mat_replay import write

    boxes = envelope_audit.calibration(out / "calibration.npz")
    rows = []
    with np.load(scans) as z:
        keys = z["keys"]
        if len(set(map(tuple, keys))) != len(keys):
            raise ValueError("duplicate departure")
        for key, samples, walls, target in zip(keys, z["samples"], z["walls"], z["targets"], strict=True):
            scan, bend = cause_report.replay(samples, walls, target, route_menu.Scan("residual", None))
            if not scan.reduced:
                continue
            paths, scores = route.forecast(samples, target, scan.goal, bend, boxes)
            for path, gaps in zip(paths, scores, strict=True):
                independent = envelope_audit.distances(samples, path, boxes)
                np.testing.assert_allclose(gaps, independent, rtol=0., atol=1e-12)
            _, selected = cause_report.replay(samples, walls, target, mirror_route.Approach(None, "axis"))
            condition, layout, seed = key
            row = dict(condition=condition, layout=layout, seed=seed, goal=scan.goal, bend=bend,
                       axis=int(selected == -bend), **{a: int(flip) for a, flip in route.choices(scores).items()})
            for side, path, values in zip(("original", "other"), paths, scores, strict=True):
                row[side + "_s"] = (len(path) - 1) / 10.
                row.update({f"{side}_{k}": d for k, d in zip(route.SHAPES, values, strict=True)})
            rows.append(row)
    write(out / "forecasts.tsv", rows)
    print(len(keys), "departures,", len(rows), "paired forecasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("scans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    predict(args.directory, args.scans, args.out)
