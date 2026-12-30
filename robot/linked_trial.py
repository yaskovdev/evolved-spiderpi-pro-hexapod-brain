"""Exp344. Keep the first raw detector outcome in the camera's history without advancing either clock."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import centre_trial, leg_trial, staged_trial


def batches():
    for batch in centre_trial.batches():
        camera, error, _ = batch[0].split("-")
        if camera != "independent" and error != "fresh":
            yield batch


def linked(room, first, *, raw, model):
    from robot import centre_error, view_persistence
    from spider import forage2d

    disc = room.disc[:, None]
    seen, angle, distance, _ = forage2d.camera(room.body, disc, np.zeros_like(disc), np.zeros((1, 1), bool),
                                               view_persistence.Visible)
    if seen[0]:
        room.mat_camera.prime(angle[0], distance[0], raw)
    return centre_error.Report(room, first, model=model)


def run(job):
    directory, _, start, _, condition, _ = job
    leg_trial.controller(directory)
    from robot import paired_report

    raw = paired_report.events(directory / start["walk"] / "ranges.jsonl")[0]["found"] is not None
    _, model, _ = condition.split("-")
    return staged_trial.run(job, measurement=partial(linked, raw=raw, model=model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
