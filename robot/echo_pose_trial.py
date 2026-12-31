"""Exp382. Run the same choice with one or five reports, stamped at the poll or the decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, staged_trial, transport_trial

ROUTES = ("region", "joint", "spinhold", "rank")
CONTROLS = ("still", "stock", "slow")
WEIGHTS = "e382f990c2de1ac6fc83cbf0db6c98b8e27b3848c28905db954cdcd0c1efb329"


@lru_cache(maxsize=1)
def predictor(path):
    from robot import rank_fit

    if sha256(path.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("not the frozen exp360 model")
    with np.load(path) as z:
        return rank_fit.Predictor(z, "rank")


def model(directory):
    return predictor(directory.parent / "exp360/models.npz")


def reference(directory, split):
    return directory.parent / ("exp360-pilot" if split == "pilot" else "exp360/test")


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import echo_pose, rank_routes, return_walk

    predict = model(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=early_trial.SECONDS)
    result = {}
    for cell in echo_pose.CELLS:
        rows, data = [], {}
        for arm in ROUTES:
            parent = "spinhold" if arm == "rank" else arm
            scan = (rank_routes.Scan(return_walk.SPEEDS, predict) if arm == "rank"
                    else staged_trial.policy(arm, return_walk.SPEEDS))
            buffer = echo_pose.Buffer(cell)
            row, trace = early_trial.prior.motion(make, key, delays, parent, None, make_scene=rank_trial.scene,
                                                  seconds=early_trial.SECONDS, scan=scan, buffer=buffer)
            row.update(arm=arm, choice=scan.choice if arm == "rank" else None)
            trace["delivered"] = np.asarray(buffer).reshape(-1, 4)
            if arm == "rank" and scan.inputs is not None:
                trace["inputs"] = scan.inputs
            rows.append(row)
            data.update({f"{arm}_{k}": v for k, v in trace.items() if k != "height_mm"})
        np.savez_compressed(out / cell / mirror_trial.filename(key), **data)
        result[cell] = rows
    return result


def main(directory, out, split, workers):
    leg_trial.controller(directory)
    from robot import echo_pose
    from robot.mat_replay import write

    model(directory)
    if not (reference(directory, split) / "audit.tsv").is_file():
        raise ValueError("wait for the exp360 audit")
    out.mkdir(parents=True, exist_ok=False)
    batches = {c: [] for c in echo_pose.CELLS}
    for cell in batches:
        (out / cell).mkdir()
    write(out / "turns.tsv", list(echo_pose.turns()))
    jobs = [(directory, out, key) for key in rank_trial.keys(split)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(run, jobs), 1):
            for cell, rows in result.items():
                batches[cell].extend(rows)
            if i % 32 == 0 or i == len(jobs):
                for cell, rows in batches.items():
                    write(out / cell / "returns.tsv", rows)
                print(i, "starts,", sum(map(len, batches.values())), "online motions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp360")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, "pilot" if args.pilot else "test", args.workers)
