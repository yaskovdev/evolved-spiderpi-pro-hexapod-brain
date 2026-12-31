"""Exp416. Restore only the training motions and label the proposed lines at departure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math
from pathlib import Path

import numpy as np

from robot import blank_turn_trial, clutter_trial, early_trial, frozen_sweep_trial, lane_trial
from robot import leg_trial, opposite_trial, transport_trial


def gaps(scan, yaw, q, posts):
    from robot import early_routes, path_correction, settle_trial, swept_clearance

    sites = (np.asarray(posts) - q[:2]) @ path_correction.axes(math.radians(settle_trial.heading(q)))
    rotation = path_correction.axes(scan.axis[0] - yaw)
    offsets = [(scan.original, scan.original / 2), *early_routes.PATHS.values()]
    lines = (swept_clearance.line(scan.distance[0], a, b, rotation) for a, b in offsets)
    return np.array([swept_clearance.line_gap(sites, line) - .025 for line in lines])


def restore(job):
    directory, key, history, ref = job
    make = leg_trial.controller(directory)
    from robot import post_pair_report, rank_routes

    _, layout, seed = key
    sample = lane_trial.draw if "-lane-" in layout else (
        opposite_trial.draw if "-other-" in layout else clutter_trial.draw)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=early_trial.SECONDS)
    scene = partial(clutter_trial.scene, sample=sample)
    row, trace = frozen_sweep_trial.motion(make, key, delays, "spinhold", None, make_scene=scene,
                                          seconds=early_trial.SECONDS)
    tick = len(history[2])
    expected = {k: v for k, v in ref.items() if k not in ("audit", "any_load", "any_clean")}
    if (blank_turn_trial.strings(row) != expected or tick != int(ref["audit"]["departure"])
            or not post_pair_report.same_inputs(history, post_pair_report.history(trace))):
        raise ValueError(f"changed training motion or delivered prefix: {key}")
    scan = rank_routes.replay(history)
    if scan.goal != row["goal"] or scan.original != row["bend"]:
        raise ValueError(f"changed endpoint or bend: {key}")
    q = trace["q"][tick, :7]
    targets = gaps(scan, history[0][-1, 2], q, sample(seed, layout)[1])
    return q, targets, blank_turn_trial.digest(trace)


def training(root):
    from robot import guard_report, lane_fit, rank_fit, rank_routes, region_report

    rows = guard_report.read(root / "exp410/departures.tsv")
    keys = [region_report.key(r) for r in rows]
    seeds = np.unique([k[2] for k in keys])
    rank_fit.check_seeds(seeds)
    if (len(keys), len(set(keys)), len(seeds)) != (2290, 2290, 578):
        raise ValueError("unexpected training population")
    histories, references, outcomes = {}, {}, {}
    for lane in (False, True):
        groups, scans = lane_fit.rooms(root, root / "exp404/train", lane)
        for key, prefix in scans.items():
            group = groups[key]
            histories[key], references[key] = prefix, group["spinhold"]
            outcomes[key] = [[1 - int(r["touch"]), int(r["hit"]), int(r["clean"]), r["any_load"]]
                             for r in (group[a] for a in rank_routes.MENU)]
    if histories.keys() != set(keys) or any(int(r["row"]) != i for i, r in enumerate(rows)):
        raise ValueError("different set or order of departures")
    return keys, histories, references, np.array([outcomes[k] for k in keys])


def label(directory, out, workers):
    leg_trial.controller(directory)
    from robot import rank_routes

    keys, histories, references, outcomes = training(directory.parent)
    out.mkdir(parents=True, exist_ok=False)
    jobs = ((directory, k, histories[k], references[k]) for k in keys)
    results = []
    with ProcessPoolExecutor(workers, initializer=leg_trial.controller, initargs=(directory,)) as pool:
        for result in pool.map(restore, jobs):
            results.append(result)
            if len(results) % 100 == 0 or len(results) == len(keys):
                print(len(results), "of", len(keys), "training departures matched", flush=True)
    q, targets, digests = zip(*results, strict=True)
    np.savez_compressed(out / "labels.npz", keys=keys, menu=rank_routes.MENU, targets=rank_routes.TARGETS,
                        q=q, gaps=targets, outcomes=outcomes, digests=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 next to exp347, exp390, exp403, exp404 and exp410")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    label(args.directory, args.out, args.workers)
