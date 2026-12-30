"""Exp344. Report navigation results against exp343, grouped by the same walk and A/B pair."""
import argparse
from pathlib import Path

from robot import centre_report, centre_trial, linked_audit, linked_trial, staged_report, staged_trial
from robot.mat_replay import write


def report(prior, out, verify, workers):
    reset = staged_report.index(prior, schedule=centre_trial.batches, reference="independent-fresh-ordinary")
    groups = staged_report.index(out, schedule=linked_trial.batches, reference="view-nearby-ordinary")
    for key, g in groups.items():
        for arm, row in g.items():
            if any(row[k] != reset[key][arm][k] for k in ("walk", "heading", "distance", "ghost", "hidden")):
                raise ValueError("unpaired initial condition")
    if verify:
        linked_audit.audit(out, prior, groups, reset, workers)
    staged_report.collect(reset, prior)
    sets = staged_report.collect(groups, out)
    summary, pairs = staged_report.summarize(sets)
    intervals = list(centre_report.comparisons(groups, sets, reset=reset))
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", intervals)):
        write(out / f"{name}.tsv", rows)
    print(len(groups) * len(staged_trial.ARMS), "paired motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp343")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.prior, args.out, args.audit, args.workers)
