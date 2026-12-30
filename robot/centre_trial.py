"""Exp343. Cross exp341's detection models with the persistence of the measured centre on Patch."""
import argparse
from functools import partial
from pathlib import Path

from robot import leg_trial, staged_trial


def batches():
    from robot.centre_error import MODELS

    for condition, layout, first, count in staged_trial.batches():
        if layout != "patch":
            continue
        camera, echo = condition.split("-")
        for model in MODELS:
            yield f"{camera}-{model}-{echo}", layout, first, count


def run(job):
    leg_trial.controller(job[0])
    from robot.centre_error import Report

    _, model, _ = job[4].split("-")
    return staged_trial.run(job, measurement=partial(Report, model=model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
