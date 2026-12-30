"""Exp343. Pair camera models by clock, but resample by walk and by original A/B pair."""
import argparse
from collections import Counter
from pathlib import Path

from robot import centre_audit, centre_trial, four_post_report, staged_report, staged_trial, width_pair_report
from robot.mat_replay import write

POLICIES = ("joint", "wait", "spinhold")
CONTROLS = ("region", "stock", "slow")
SENSITIVITY = (*POLICIES, *CONTROLS)


def comparisons(groups, sets, *, reset=None):
    arms = [(a, b) for a in POLICIES for b in CONTROLS]
    arms.extend(pair for pair in staged_report.CONTRASTS if pair not in arms)
    for (condition, layout), batch in sets.items():
        if Counter(g["region"]["walk"] for g in batch) != {f"{k}{i}": 4 for k in "ab" for i in range(1, 7)}:
            raise ValueError("incomplete A/B pair")
        camera, model, echo = condition.split("-")
        paired = []
        base = "fresh" if reset is None else "reset"
        for g in batch:
            ref = g["region"]
            seed = int(ref["seed"])
            old = (groups[f"{camera}-fresh-{echo}", layout, seed] if reset is None
                   else reset[condition, layout, seed])
            paired.append(dict(g, region=dict(ref, pair=ref["walk"][1:]),
                               **{f"{a}-{base}": old[a] for a in SENSITIVITY}))
        contrasts = arms.copy()
        if model != "fresh" or reset is not None:
            contrasts.extend((a, f"{a}-{base}") for a in SENSITIVITY)
        for r in width_pair_report.intervals({(condition, layout): paired}, seed=343 if reset is None else 344,
                                             contrasts=contrasts,
                                             metrics=four_post_report.METRICS, patch_units=("walk", "pair")):
            delta = [float(g[r["arm"]][r["metric"]]) - float(g[r["base"]][r["metric"]]) for g in paired]
            yield dict(**r, increased=sum(d > 0 for d in delta), decreased=sum(d < 0 for d in delta))


def report(out, prior, workers):
    groups = staged_report.index(out, schedule=centre_trial.batches, reference="independent-fresh-ordinary")
    if prior:
        centre_audit.audit(out, prior, groups, workers)
    sets = staged_report.collect(groups, out)
    summary, pairs = staged_report.summarize(sets)
    intervals = list(comparisons(groups, sets))
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", intervals)):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(groups) * len(staged_trial.ARMS), "scored motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", type=Path, metavar="EXP341")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.out, args.audit, args.workers)
