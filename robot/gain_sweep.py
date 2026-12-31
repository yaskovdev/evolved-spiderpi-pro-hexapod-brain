"""Exp422. Exact comparisons for one cut shared by every room and both searches."""
from collections import defaultdict

import numpy as np

from robot import gain_choices

METRICS = ("touch", "hit", "clean", "any_load", "contact_ms")


def results(batch, method):
    def values(row):
        bits = [(row[k] >> row[method]) & 1 for k in METRICS[:-1]]
        ms = 1000 * float(row[method + "_contact_s"])
        if abs(ms - round(ms)) > 1e-6:
            raise ValueError("sub-millisecond contact")
        return *bits, round(ms)

    return np.array([values(row) for row in batch], dtype=np.int64)


def sweep(cuts, scores, a, b):
    """Start at B, then restore all A's with score <= cut. Never switch a -inf."""
    order = np.argsort(scores)
    restored = np.searchsorted(scores[order], cuts, side="right")
    changes = np.vstack((np.zeros_like(a[:1]), (a - b)[order].cumsum(axis=0)))
    return len(a) - restored, b.sum(axis=0) + changes[restored]


def tables(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["room"], row["search"]].append(row)
    bounds, curves = [], []
    for (condition, room, search), batch in groups.items():
        group = dict(condition=condition, room=room, search=search, n=len(batch))
        a, b = (results(batch, m) for m in ("practice", "ratio"))
        low, high = np.minimum(a, b).sum(axis=0), np.maximum(a, b).sum(axis=0)
        bounds.append(dict(group, departure=sum(r["departure"] for r in batch),
                           different=sum(r["practice"] != r["ratio"] for r in batch),
                           min_touch=low[0], max_hit=high[1], max_clean=high[2], max_load=high[3], min_ms=low[4]))
        for rule in gain_choices.RULES:
            margins = [gain_choices.margin(r, rule) for r in batch]
            scores = np.array([-np.inf if s is None else s for s in margins])
            # A local curve changes only at these scores. At a shared cut take its last row <= cut.
            cuts = np.unique(np.r_[-np.inf, scores, 0., np.inf])
            switched, totals = sweep(cuts, scores, a, b)
            for row, value in zip(batch, scores, strict=True):
                if row[rule] != row["ratio" if value > 0 else "practice"]:
                    raise ValueError("fixed switch differs from zero cut")
            np.testing.assert_array_equal(totals[cuts.searchsorted(0.)], results(batch, rule).sum(axis=0))
            for cut, count, values in zip(cuts, switched, totals, strict=True):
                curves.append(dict(group, rule=rule, cut=cut, switched=count,
                                   **dict(zip(METRICS, values, strict=True))))
    return bounds, curves


def common(curves, rule):
    groups = defaultdict(list)
    for row in curves:
        if row["rule"] == rule and row["search"] == "reveal" and row["condition"].startswith("both-"):
            groups[row["room"] + "_" + row["condition"].split("-")[1]].append(row)
    if set(groups) != {"centre_native", "centre_block", "gate_native", "gate_block"}:
        raise ValueError("expected both streams and both layouts")
    cuts = np.unique([r["cut"] for batch in groups.values() for r in batch])
    rows = [dict(rule=rule, cut=c) for c in cuts]
    for name, batch in groups.items():
        index = np.searchsorted([r["cut"] for r in batch], cuts, side="right") - 1
        for row, i in zip(rows, index, strict=True):
            row.update({f"{name}_{k}": batch[i][k] for k in ("switched", *METRICS)})
    return rows
