"""Exp373. Compare frozen and hindsight margins on the same walks at the same miss budgets."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import floor_post as post, guard_report, margin_audit, margin_trial as trial, motion_margin as margin
from robot.mat_replay import write

PRIMARY = ("held", 0., 1.)


def evaluate(walk, rows, method, cut, column):
    truth = np.concatenate([r.truth for r in rows])
    scores = np.concatenate([r.scores for r in rows])
    inside = truth <= post.EPS
    warning = np.zeros(len(truth), bool) if column is None else scores[:, column] <= cut
    miss, false = inside & ~warning, ~inside & warning
    n, f = int(inside.sum()), int((~inside).sum())
    worst = scores[miss, 0].max(initial=0.) if column is not None else np.nan
    return dict(method=method, cut=cut, walk=walk, blocks=len(rows), positive=n, clear=f,
                miss=int(miss.sum()), false=int(false.sum()), worst_mm=worst,
                miss_pct=100. * miss.sum() / n if n else np.nan, false_pct=100. * false.sum() / f if f else np.nan)


def combine(items):
    both = [r for r in items if r["positive"] and r["clear"]]
    counts = {k: sum(r[k] for r in items) for k in ("blocks", "positive", "clear", "miss", "false")}
    rates = {k: np.mean([r[k] for r in both]) if both else np.nan for k in ("miss_pct", "false_pct")}
    return dict(walks=len(items), complete=len(both), **counts, **rates, worst_mm=max(r["worst_mm"] for r in items))


def limits(out):
    table = guard_report.read(out / "limits.tsv")
    return {r["omitted"]: np.array([float(r[k]) for k in margin.METHODS]) for r in table}


def comparisons(batch, cuts, primary):
    yield "control", "still", 0., None
    yield "control", "gait", 0., 0
    yield "control", "plus20", 1000 * (post.BUFFER + post.EPS), 0
    for omitted, cut in cuts.items():
        if omitted == "none" or primary:
            policy = "frozen" if omitted == "none" else "without-" + omitted
            for i, method in enumerate(margin.METHODS):
                yield policy, method, cut[i], i
    pos = list(trial.positives(batch).values())
    for risk in (10, 5, 1):
        cut = margin.thresholds(pos, risk / 100)
        for i, method in enumerate(margin.METHODS):
            yield f"matched{risk}", method, cut[i], i


def summarize(cases, cuts):
    walks, summary = [], []
    for settings, batch in cases.items():
        for sample in ("all", "dense"):
            selected = [r for r in batch if sample == "all" or r.dense]
            groups = trial.by_walk(selected)
            primary = settings == PRIMARY and sample == "all"
            for policy, method, cut, column in comparisons(selected, cuts, primary):
                key = dict(sample=sample, clock=settings[0], shift=settings[1], scale=settings[2], policy=policy)
                items = [evaluate(walk, rows, method, cut, column) for walk, rows in groups.items()]
                walks.extend(dict(**key, **r) for r in items)
                result = combine(items)
                if primary and result["complete"] < 8:
                    raise ValueError("too few paired approaches")
                summary.append(dict(**key, method=method, cut=cut, **result))
    return walks, summary


def main(root, out, audit):
    moments = np.load(out / "moment.npy")
    cuts = limits(out)
    if audit:
        np.testing.assert_array_equal(moments, trial.fit(root))
        trained = trial.calibrate(root, moments)
        if {r["omitted"] for r in trained} != set(cuts):
            raise ValueError("changed calibration walks")
        for r in trained:
            np.testing.assert_array_equal(cuts[r["omitted"]], [r[k] for k in margin.METHODS])
    prior = margin_audit.previous(root)
    checks = [] if audit else None
    cases = defaultdict(list)
    for case in trial.windows(root, {"fit", "calibrate", "test"}):
        for settings, row in trial.samples(case, moments, audit=checks):
            margin_audit.baseline(row, prior.pop((row.walk, row.block, *settings)))
            if not row.walk.startswith("reset"):
                cases[settings].append(row)
    if prior:
        raise ValueError("unmatched exp372 scores")
    walks, summary = summarize(cases, cuts)
    if audit:
        write(out / "audit.tsv", checks)
    write(out / "walks.tsv", walks)
    write(out / "summary.tsv", summary)
    for r in summary:
        if (r["clock"], r["shift"], r["scale"]) == PRIMARY and r["sample"] == "all":
            print(r["policy"], r["method"], *(round(r[k], 4) for k in ("cut", "miss_pct", "false_pct", "worst_mm")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.root, args.out, args.audit)
