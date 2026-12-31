"""Exp425. Where a fresh range and a possible clean rescue coincide. Strictly post hoc."""
from collections import defaultdict

import numpy as np


def opportunity(original, start, alarm, events, alternatives, delay):
    from robot import region_report, return_body

    strike = int(original["touch"])
    leave = int(start["departure"] or 0)
    fork = leave + delay * return_body.HZ
    ready = bool(int(start[f"at{delay}"]))
    if ready != bool(alternatives) or ready and not leave:
        raise ValueError("decision and alternatives disagree")
    first = round(float(original["first_s"]) * 500) if strike else None
    before = ready and strike and fork * region_report.STEPS <= first
    initial = bool(strike and int(alarm["clean"]))
    clean = [r for r in alternatives if int(r["clean"])]
    clear = any(not int(r["touch"]) for r in alternatives)
    if strike and clear and not before:
        raise ValueError("rescued a strike in the shared past")
    saved = bool(strike and clean)
    relevant = [e for e in events if e["post"] == original["obstacle"]]
    prior = any(int(e["tick"]) <= leave for e in relevant)
    new = [e for e in relevant if before and leave < int(e["tick"]) <= fork]
    fresh = bool(new)
    shorter = any(float(e["delivered"]) < float(e["omitted"]) for e in new)
    sonar = any(e["sensor"] == "sonar" for e in new)
    sector = any(e["sensor"] == "sector" for e in new)
    seen = any(leave < int(k) <= fork for k in start["seen"].split(",") if k)
    missed = strike and alarm["warn_alarm"] == "0"
    distinct = len({r["digest"] for r in clean})
    flags = dict(reached=ready, strike=strike, missed=missed, before=before, initial=initial,
                 clear=strike and clear, rescued=saved, retained=saved and initial,
                 lost=initial and not saved, gained=saved and not initial,
                 two=initial and len(clean) >= 2, distinct=initial and distinct >= 2,
                 earlier=strike and prior, fresh=fresh, mat=before and seen, joint=saved and fresh,
                 joint_new=saved and fresh and not prior, joint_missed=saved and fresh and missed,
                 joint_shorter=saved and shorter, joint_sonar=saved and sonar, joint_sector=saved and sector,
                 joint_mat=saved and seen, clear_fresh=strike and clear and fresh)
    return {k: int(v) for k, v in flags.items()}


def counts(windows):
    groups = defaultdict(list)
    for row in windows:
        groups[row["condition"], row["room"], row["delay"]].append(row)
    totals, intervals = [], []
    rng = np.random.default_rng(425)
    weights = rng.multinomial(128, np.full(128, 1 / 128), size=10000).astype(float)
    for (condition, room, delay), batch in groups.items():
        seeds, index, ns = np.unique([r["seed"] for r in batch], return_inverse=True, return_counts=True)
        if len(seeds) != 128 or not np.all(ns == 2):
            raise ValueError("missing flank or draw")
        keys = [k for k in batch[0] if k not in ("condition", "room", "layout", "seed", "delay")]
        sums = np.zeros((len(seeds), len(keys)))
        np.add.at(sums, index, [[r[k] for k in keys] for r in batch])
        tag = dict(condition=condition, room=room, delay=delay, n=len(batch))
        total = dict(zip(keys, sums.sum(axis=0).astype(int), strict=True))
        totals.append(dict(tag, **total))
        samples = weights @ sums
        for name in ("rescued", "joint", "joint_new", "joint_missed", "retained", "two", "distinct"):
            value = total[name]
            draw = samples[:, keys.index(name)]
            if name in ("retained", "two", "distinct"):
                value /= total["initial"]
                draw = draw / samples[:, keys.index("initial")]
                name += "_fraction"
            low, high = np.percentile(draw, [2.5, 97.5])
            intervals.append(dict(tag, metric=name, value=value, low=low, high=high))
    return totals, intervals
