"""Exp415. Freeze choices from delivered ranges and exp414 scores before restoring any room."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from robot import leg_trial, route_support_choices


def measure(history, boxes):
    from robot import rank_routes, swept_clearance

    reports, views, _ = history
    scan = rank_routes.replay(history)
    sites = swept_clearance.endpoints(reports, views[:, 4:11])
    gaps = swept_clearance.forecast(scan, reports[-1, 2], len(views), sites, boxes)
    return scan.goal, scan.original, len(sites), gaps


def decisions(root, name, histories, gaps, counts):
    from robot import guard_report, rank_routes, region_report, swept_clearance

    source = root / "exp414"
    rows = guard_report.read(source / f"{name}-choices.tsv")
    with np.load(source / f"{name}-scores.npz") as z:
        np.testing.assert_array_equal(z["keys"], list(histories))
        np.testing.assert_array_equal(z["menu"], rank_routes.MENU)
        np.testing.assert_array_equal(z["targets"], rank_routes.TARGETS)
        scores = z["scores"][:, list(z["methods"]).index("history")]
    for key, row, x, matrix, count in zip(histories, rows, scores, gaps, counts, strict=True):
        if region_report.key(row) != key or rank_routes.select(x) != row["history"]:
            raise ValueError("changed History score or order")
        selected = swept_clearance.choose(x, matrix)
        if any((arm == "spinhold") != (row["history"] == "spinhold") for arm in selected.values()):
            raise ValueError("changed eligibility")
        yield dict(condition=key[0], layout=key[1], seed=key[2], goal=int(row["goal"]), bend=float(row["bend"]),
                   sites=count, history=row["history"], **selected)


def replay(root, out, *, pool=None, boxes=None):
    from robot import guard_report, post_pair_report, rank_routes, region_report, swept_clearance
    from robot.mat_replay import write

    for name, source in route_support_choices.SOURCES.items():
        histories = post_pair_report.load(root / f"{source}.npz")
        path, table = out / f"{name}.npz", out / f"{name}-choices.tsv"
        labels = dict(keys=list(histories), methods=swept_clearance.METHODS, menu=rank_routes.MENU[1:])
        if pool is not None:
            results = pool.map(partial(measure, boxes=boxes), histories.values(), chunksize=8)
            goals, bends, counts, gaps = map(np.asarray, zip(*results, strict=True))
        else:
            with np.load(path) as z:
                for k, v in labels.items():
                    np.testing.assert_array_equal(z[k], v)
                gaps, counts = z["gaps"], z["counts"]
        rows = list(decisions(root, name, histories, gaps, counts))
        if pool is not None:
            np.testing.assert_array_equal(goals, [r["goal"] for r in rows])
            np.testing.assert_array_equal(bends, [r["bend"] for r in rows])
            np.savez_compressed(path, **labels, gaps=gaps, counts=counts)
            write(table, rows)
            print(name, len(rows), "decisions frozen", flush=True)
        else:
            for row, saved in zip(rows, guard_report.read(table), strict=True):
                if {k: str(v) for k, v in row.items()} != saved:
                    raise ValueError("changed locked choice")
        yield name, histories, {region_report.key(r): r for r in rows}, dict(zip(histories, gaps, strict=True))


def freeze(directory, out, workers):
    leg_trial.controller(directory)
    from robot import envelope_audit

    boxes = envelope_audit.calibration(directory.parent / "exp352/calibration.npz")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=leg_trial.controller, initargs=(directory,)) as pool:
        for _ in replay(directory.parent, out, pool=pool, boxes=boxes):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    freeze(args.directory, args.out, args.workers)
