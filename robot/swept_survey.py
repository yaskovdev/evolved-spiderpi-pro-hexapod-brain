"""Exp415. Analyst-only comparison at the simulated pose after decisions have been locked."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from robot import blank_turn_report, blank_turn_trial, flank_trial, frozen_sweep_trial, leg_trial
from robot import post_visibility, swept_choices, transport_trial


def reference(directory, room, key, step):
    if not step:
        return post_visibility.motion(directory, room, key)[:2]
    make = leg_trial.controller(directory)
    from robot import blank_turn, return_walk

    scene = partial(flank_trial.scene, directory=directory, sample=post_visibility.ROOMS[room])
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=flank_trial.SECONDS)
    scan = blank_turn.Scan(return_walk.SPEEDS, "reveal")
    row, trace = frozen_sweep_trial.motion(make, key, delays, "spinhold", None, make_scene=scene,
                                          seconds=flank_trial.SECONDS, search_move=scan)
    if not scan.lateral:
        raise ValueError("missing search step")
    return dict(row, arm="reveal"), trace


def restore(job):
    directory, room, key, step, history, old, check, boxes = job
    row, trace = reference(directory, room, key, step)
    from robot import path_correction, post_pair_report, rank_routes, settle_trial, swept_clearance

    digest = blank_turn_trial.digest(trace)
    if (dict(room=room, **blank_turn_trial.strings(row)) != old or digest != check["digest"]
            or not post_pair_report.same_inputs(history, post_pair_report.history(trace))):
        raise ValueError(f"changed reference or observations: {room} {key}")
    reports, views, actions = history
    if len(actions) != int(check["departure"]):
        raise ValueError("different departure time")
    q = trace["q"][len(actions), :7]
    posts = np.asarray(post_visibility.ROOMS[room](key[2], key[1])[1])
    if posts.shape != (4, 2):
        raise ValueError("expected four posts")
    sites = (posts - q[:2]) @ path_correction.axes(math.radians(settle_trial.heading(q)))
    scan = rank_routes.replay(history)
    gaps = swept_clearance.forecast(scan, reports[-1, 2], len(views), sites, boxes) - .025
    return q, sites, gaps, digest


def survey(directory, out, workers):
    leg_trial.controller(directory)
    from robot import envelope_audit, rank_routes, swept_clearance

    root = directory.parent
    locked = [(name, h) for name, h, _, _ in swept_choices.replay(root, out) if name != "old"]
    if sum(len(h) for _, h in locked) != 1920:
        raise ValueError("missing departure")
    boxes = envelope_audit.calibration(root / "exp352/calibration.npz")
    rows, checks = (blank_turn_report.indexed(root / "exp412" / f"{name}.tsv") for name in ("returns", "audit"))
    with ProcessPoolExecutor(workers, initializer=leg_trial.controller, initargs=(directory,)) as pool:
        for name, histories in locked:
            dest = out / f"{name}-survey.npz"
            room, step = name.removesuffix("-step"), name.endswith("-step")
            jobs = []
            for key, history in histories.items():
                label = room, *key, "reveal" if step else "spinhold"
                jobs.append((directory, room, key, step, history, rows[label], checks[label], boxes))
            results = []
            for result in pool.map(restore, jobs):
                results.append(result)
                if len(results) % 100 == 0 or len(results) == len(jobs):
                    print(name, len(results), "of", len(jobs), "simulated departures matched", flush=True)
            q, sites, gaps, digests = zip(*results, strict=True)
            np.savez_compressed(dest, keys=list(histories), methods=swept_clearance.METHODS, menu=rank_routes.MENU[1:],
                                q=q, sites=sites, gaps=gaps, digests=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    survey(args.directory, args.out, args.workers)
