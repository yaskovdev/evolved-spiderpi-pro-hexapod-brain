"""Exp388. Cross gait and travel estimate, keeping the original selector and local stop."""
import argparse
from functools import partial
from pathlib import Path

from robot import early_trial, leg_trial, stance_trial, stride_model

CASES = {f"{gait}-{fit}": (gait, fit) for gait in stride_model.GAITS for fit in stride_model.FITS}
INSETS = {a: 0. if g == "spinhold" else stance_trial.INSETS[g] for a, (g, _) in CASES.items()}


def calibration(directory):
    return stride_model.load(directory.parent / "exp387-bench/bench.tsv")


def run(job):
    directory, _, _ = job
    leg_trial.controller(directory)
    models = calibration(directory)
    estimates = {a: partial(stride_model.estimate, weights=models[g][k]) for a, (g, k) in CASES.items()}
    return stance_trial.run(job, insets=INSETS, estimates=estimates)


def main(directory, out, workers, pilot, audit):
    leg_trial.controller(directory)
    if audit:
        from robot import stride_audit

        stride_audit.audit(directory, out, workers, pilot)
    else:
        calibration(directory)
        out.mkdir(exist_ok=False, parents=True)
        early_trial.main(directory, out, workers, schedule=partial(stance_trial.prior.keys, pilot), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp383 and exp387-bench")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot, args.audit)
