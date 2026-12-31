"""Exp418. Separate recognising a changed view from choosing the more successful expert."""
from collections import defaultdict

import numpy as np

from robot import mat_shadow, priority_stages


def records(runs, rooms, originals, sets, transfer):
    for source, key, row, paths, group in priority_stages.menus(rooms, originals, sets, transfer):
        cue = runs[source][1].get(key)
        if bool(paths) != (cue is not None):
            raise ValueError("unmatched departure")
        prefix = "reveal-" if row["search"] == "reveal" else ""
        options = {k: group[prefix + k] for k in mat_shadow.EXPERTS}
        lane, loose = options.values()
        a, b = int(lane["clean"]), int(loose["clean"])
        switches = mat_shadow.switches(cue) if cue else {}
        scores = mat_shadow.scores(cue) if cue else {}
        for rule in mat_shadow.RULES:
            chosen = group[prefix + rule]
            expected = options[switches[rule]] if cue else group[row["search"]]
            if any(chosen[k] != expected[k] for k in ("arm", "touch", "hit", "clean", "any_load", "contact_s")):
                raise ValueError("not the chosen walk")
            yield dict(row, rule=rule, score=scores.get(rule), expert=switches.get(rule), lane=lane["arm"],
                       loose=loose["arm"], different=int(lane["arm"] != loose["arm"]),
                       lane_only=a * (1 - b), loose_only=b * (1 - a), both=a * b, neither=(1 - a) * (1 - b),
                       floor=min(int(p["touch"]) for p in options.values()), picked=chosen["arm"],
                       touch=int(chosen["touch"]), hit=int(chosen["hit"]), clean=int(chosen["clean"]),
                       any_load=chosen["any_load"], contact_s=chosen["contact_s"])


def decisions(rows):
    groups = defaultdict(list)
    for r in rows:
        tag = r["condition"], r["search"], r["rule"]
        groups[*tag, r["room"]].append(r)
        if r["room"] != "old":
            groups[*tag, "pooled"].append(r)
    for (condition, search, rule, room), batch in groups.items():
        fields = ("departure", "different", "lane_only", "loose_only", "both", "neither", "floor", "touch",
                  "hit", "clean", "any_load")
        counts = {k: sum(int(r[k]) for r in batch) for k in fields}
        if sum(counts[k] for k in ("lane_only", "loose_only", "both", "neither")) != len(batch):
            raise ValueError("missing option pair")
        yield dict(condition=condition, room=room, search=search, rule=rule, n=len(batch), **counts,
                   took_loose=sum(r["expert"] == "loosepair" for r in batch),
                   ceiling=len(batch) - counts["neither"], right=counts["clean"] - counts["both"])


def paired(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["room"] == "old" or r["rule"] == "reverse":
            continue
        tag = r["condition"], r["search"], r["rule"], r["layout"], r["seed"]
        if r["room"] in groups[tag]:
            raise ValueError("duplicate placement")
        groups[tag][r["room"]] = r["score"]
    for (condition, search, rule, layout, seed), pair in groups.items():
        a, b = pair["gate"], pair["centre"]
        both = a is not None and b is not None
        win = .5 if both and abs(b - a) <= 1e-12 else float(b > a) if both else None
        yield dict(condition=condition, search=search, rule=rule, layout=layout, seed=seed, gate=a, centre=b,
                   win=win, gate_only=int(a is not None and not both), centre_only=int(b is not None and not both),
                   neither=int(a is None and b is None))


def ranks(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["condition"], p["search"], p["rule"]].append(p)
    weights = np.random.default_rng(418).multinomial(128, np.full(128, 1. / 128), 10000)
    for (condition, search, rule), batch in groups.items():
        ids, index, counts = np.unique([p["seed"] for p in batch], return_inverse=True, return_counts=True)
        if len(ids) != 128 or np.any(counts != 2):
            raise ValueError("expected both flanks on every draw")
        values = np.array([[p["win"] or 0., p["win"] is not None] for p in batch])
        totals = np.zeros((len(ids), 2))
        np.add.at(totals, index, values)
        numerator, denominator = (weights @ totals).T
        low, high = np.percentile(numerator / denominator, [2.5, 97.5])
        wins, n = totals.sum(axis=0)
        yield dict(condition=condition, search=search, rule=rule, n=len(batch), paired=int(n),
                   **{k: sum(p[k] for p in batch) for k in ("gate_only", "centre_only", "neither")},
                   higher=sum(p["win"] == 1. for p in batch), ties=sum(p["win"] == .5 for p in batch),
                   rate=wins / n, low=low, high=high)
