"""Exp406. How many common routes survive the ranking and the checks? Never use outcomes to choose."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import family_report, flank_report, flank_trial, frozen_sweep_report, leg_trial, set_fit, shortlist
from robot import twin_film, twin_report

SIZES = (1, 4, 8, 21)
ARMS = (*twin_report.BASES, *shortlist.METHODS)
CONTRASTS = [(top, base) for top in shortlist.TOP.values() for base in ARMS if base != top]


def coverage(good, offered):
    """Entry i,j: number of starts in draw i served by the four lists of draw j."""
    n, views, paths = offered.shape
    hits = good.astype(int) @ offered.reshape(-1, paths).T > 0
    return hits.reshape(n, n, views).sum(axis=2)


def estimates(matrix, complete, weights):
    """Permute whole lists within the complete draws in each bootstrap sample."""
    observed = np.diag(matrix)
    counts = weights[:, complete]
    matches = matrix[np.ix_(complete, complete)]
    n = counts.sum(axis=1)
    shuffled = ((counts @ matches) * counts).sum(axis=1) / np.maximum(1, n)
    paired = counts @ observed[complete]
    return dict(total=weights @ observed, paired=paired, shuffled=shuffled, gain=paired - shuffled)


def masks(ranks, passed, chosen, top, k):
    offered = ranks <= k
    kept = offered & passed
    return dict(listed=offered, kept=kept, chosen=kept & chosen, top=offered & top,
                shared=offered.all(axis=1, keepdims=True), shared_kept=kept.all(axis=1, keepdims=True))


def lists(groups, choices, fields, mode, method):
    paths = fields["paths"]
    cells = [side + "-" + stream for side, stream in product(("left", "right"), flank_trial.STREAMS)]
    keys = [[("view-mid-" + mode, cell, seed) for cell in cells] for seed in flank_trial.SEEDS]
    index = {key: i for i, key in enumerate(choices)}
    pos = fields["methods"].index(method)
    shape = (len(keys), len(cells), len(paths))
    ranks = np.full(shape, len(paths) + 1)
    passed, chosen, top = (np.zeros(shape, dtype=bool) for _ in range(3))
    clean = np.zeros(shape, dtype=bool)
    for i, row in enumerate(keys):
        for j, key in enumerate(row):
            if key not in choices:
                continue
            ranks[i, j] = fields["ranks"][index[key], pos]
            passed[i, j] = fields["passed"][index[key], pos].all(axis=1)
            chosen[i, j] = np.asarray(paths) == choices[key][method]
            top[i, j] = np.asarray(paths) == choices[key][shortlist.TOP[method]]
            clean[i, j] = [int(groups[key][a]["clean"]) for a in paths]
    return clean.all(axis=1), ranks, passed, chosen, top


def diagnose(out, groups, choices, fields):
    from robot.mat_replay import write

    n = len(flank_trial.SEEDS)
    bootstrap = np.random.default_rng(406).multinomial(n, np.full(n, 1. / n), size=10000)
    weights = np.vstack((np.ones(n), bootstrap))
    details, totals = [], []
    for mode, method in product(flank_trial.MODES, shortlist.TOP):
        good, ranks, passed, chosen, top = lists(groups, choices, fields, mode, method)
        complete = (ranks == 1).any(axis=2).all(axis=1)
        for k in SIZES:
            header = dict(condition=mode, method=method, k=k)
            rows = [dict(**header, seed=seed, complete=int(complete[i]), good=int(good[i].sum()))
                    for i, seed in enumerate(flank_trial.SEEDS)]
            for metric, offered in masks(ranks, passed, chosen, top, k).items():
                matrix = coverage(good, offered)
                for row, count in zip(rows, np.diag(matrix), strict=True):
                    row[metric] = int(count)
                for stat, values in estimates(matrix, complete, weights).items():
                    low, high = np.percentile(values[1:], [2.5, 97.5])
                    totals.append(dict(**header, metric=metric, stat=stat, n=n, complete=int(complete.sum()),
                                       count=values[0], low=low, high=high))
            details.extend(rows)
    write(out / "coverage.tsv", totals)
    write(out / "lists.tsv", details)


def summarize(out, name, sets, metrics):
    twin_report.summarize(out, name, sets, metrics, arms=ARMS, seed=406, contrasts=CONTRASTS,
                          show=shortlist.METHODS)


def gates(directory, out, models, online):
    from robot.mat_replay import write

    source = directory.parent / "exp397"
    histories, choices, fields = shortlist.decisions(directory, source, out, "gate", models, verify=True)
    groups, sets, paired, details = twin_report.gate_groups(source, histories, choices, methods=shortlist.METHODS)
    if online:
        repeats = []
        for method, top in shortlist.TOP.items():
            keys = family_report.repeat_keys(choices, top, base=method)
            trials = twin_report.exercise(directory, out, histories, choices, groups, models[method],
                                          method=top, keys=keys, checked=False)
            repeats.extend(dict(method=top, **r) for r in trials)
        write(out / "online.tsv", repeats)
    four, rows = family_report.fours(groups, ARMS)
    write(out / "draws.tsv", rows)
    write(out / "flanks.tsv", details)
    flows = [dict(condition=c, layout=layout, arm=a, base=b,
                  choices=sum(g[a]["arm"] != g[b]["arm"] for g in batch), **flank_report.flows(batch, a, b))
             for (c, layout), batch in sets.items() for a, b in CONTRASTS]
    write(out / "flows.tsv", flows)
    summarize(out, "summary", sets, flank_report.METRICS)
    summarize(out, "joint", paired, flank_report.PAIRED)
    summarize(out, "four", four, family_report.FOUR)
    diagnose(out, groups, choices, fields)


def report(directory, out, online):
    leg_trial.controller(directory)
    root = directory.parent
    models = set_fit.predictors(root, root / "exp405")
    gates(directory, out, models, online)
    source = root / "exp360/test"
    _, choices, _ = shortlist.decisions(directory, source, out, "old", models, verify=True)
    sets = twin_report.transfer_sets(source, choices, methods=shortlist.METHODS)
    summarize(out, "transfer", sets, frozen_sweep_report.METRICS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp397, exp403 and exp405")
    parser.add_argument("out", type=Path, help="exp406 with sealed decisions")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--online", action="store_true", help="also walk eight Top decisions per method")
    action.add_argument("--film", nargs="+", metavar="PANEL", help="seed mode layout:arm ...")
    args = parser.parse_args()
    if args.film:
        seed, mode, *panels = args.film
        twin_film.film(args.directory, args.out, int(seed), mode, panels, study="406", methods=shortlist.METHODS)
    else:
        report(args.directory, args.out, args.online)
