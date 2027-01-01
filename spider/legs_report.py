"""
Sums up body3d teacher --each tables (pc/teacher.sh legs) by the judge (AGENTS.md, task-and-progress.md): for each
arena set, world and flat, the measure (score on six legs: net energy in batteries less the contacts' price) with its
95 % interval over the arenas (Student's t) and the blows a day (pooled: all the lives' blows over all the days they
lived) with the exact one-sided 95 % Poisson upper bound; the same arenas in the flat world beside it, the deaths, the
seconds touching awake and the falls; the difference six legs less flat split into what the touching costs, what the
blows cost (at each row's touch_price and blow_price) and the rest, the energy. The sets: test (flats in
worlds/test), validation (the training flats' arenas from seed 3000000) and training.

The verdict, only on the test and on lives of a week (604800 s) or longer: solved when in every flat and world apart,
each with all its 16 arenas, none died, the measure's 95 % interval lies above 0 and the blows a day's Poisson upper
bound is at most 1. On shorter lives, or fewer arenas, there is none.

    python -m spider.legs_report runs/exp465/*.tsv
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

WEEK = 7 * 24 * 3600.0
DAY = 24 * 3600.0
# The old tables (before the judge's commit) have no prices: these were score's then (batteries at --life 600).
OLD_TOUCH, OLD_BLOW = 0.001, 0.1


def rows(paths):
    for path in paths:
        with open(path) as f:
            yield from csv.DictReader(f, delimiter="\t")


VALIDATION = 3_000_000
# The arenas a flat and world a verdict takes.
VERDICT_ARENAS = 16


def arena_set(row):
    if Path(row["flat"]).parent.name == "test":
        return "test"
    return "validation" if int(row["seed"]) >= VALIDATION else "training"


def flat_name(row):
    return Path(row["flat"]).stem.replace("flat", "home") if row["flat"] else "square"


def mean_ci(values):
    """The mean and its 95 % interval's half width (Student's t)."""
    a = np.asarray(values, float)
    if len(a) < 2:
        return a.mean(), float("nan")
    return a.mean(), stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))


def pooled_rate(counts, times):
    """All the counts over all the times (a rate pooled over lives, as task-and-progress.md's blows a day) and its
    95 % interval's half width: a ratio's, by the delta method over the lives (Student's t)."""
    c, t = np.asarray(counts, float), np.asarray(times, float)
    rate = c.sum() / max(t.sum(), 1e-9)
    if len(c) < 2:
        return rate, float("nan")
    spread = (c - rate * t).std(ddof=1) / (t.mean() * math.sqrt(len(c)))
    return rate, stats.t.ppf(0.975, len(c) - 1) * spread


def poisson_upper(count, time):
    """The exact one-sided 95 % upper bound of a Poisson rate: count events in time."""
    return stats.chi2.ppf(0.95, 2 * (round(count) + 1)) / 2 / max(time, 1e-9)


def blows_a_day(rows, prefix=""):
    """The rows' blows a day pooled (pooled_rate), its 95 % interval's half width and the exact one-sided 95 % Poisson
    upper bound (the verdict's)."""
    counts, times = [float(r[prefix + "blows"]) for r in rows], [float(r[prefix + "lived"]) for r in rows]
    rate, half = pooled_rate(counts, times)
    return rate * DAY, half * DAY, poisson_upper(sum(counts), sum(times) / DAY)


def touching(row, prefix=""):
    return float(row.get(prefix + "touching_awake") or row[prefix + "touching"])


def judged(groups):
    """The measure and the blows a day, with their 95 % intervals, per group."""
    print(f"{'set':10} {'world':8} {'flat':6} {'n':>4}  {'measure (95 %)':>24} {'blows a day (95 %)':>24} "
          f"{'upper':>6} {'touch s':>8} {'died':>5} {'fell':>4}")
    out = {}
    for key, rs in sorted(groups.items()):
        m = mean_ci([float(r["score"]) for r in rs])
        b = blows_a_day(rs)
        died = sum(int(r["died"]) for r in rs)
        out[key] = {"low": m[0] - m[1], "upper": b[2], "died": died, "n": len(rs)}
        print(f"{key[0]:10} {key[1]:8} {key[2]:6} {len(rs):4}  {m[0]:+8.3f} [{m[0] - m[1]:+6.3f}, {m[0] + m[1]:+6.3f}] "
              f"{b[0]:8.2f} [{b[0] - b[1]:6.2f}, {b[0] + b[1]:6.2f}] {b[2]:6.2f} "
              f"{np.mean([touching(r) for r in rs]):8.0f} {died:5} {sum(int(r['fell']) for r in rs):4}")
    return out


def table(groups):
    print(f"{'set':10} {'world':8} {'flat':6} {'n':>4}  {'score 6 legs':>15} {'score flat':>15} {'diff':>15}  "
          f"{'died 6/flat':>11} {'touch s 6/flat':>15} {'blows 6/flat':>13}")
    for (kind, world, flat), rs in sorted(groups.items()):
        six = mean_ci([float(r["score"]) for r in rs])
        flt = mean_ci([float(r["flat_score"]) for r in rs])
        diff = mean_ci([float(r["score"]) - float(r["flat_score"]) for r in rs])
        died = sum(int(r["died"]) for r in rs), sum(int(r["flat_died"]) for r in rs)
        touch = np.mean([touching(r) for r in rs]), np.mean([touching(r, "flat_") for r in rs])
        blows = np.mean([float(r["blows"]) for r in rs]), np.mean([float(r["flat_blows"]) for r in rs])
        print(f"{kind:10} {world:8} {flat:6} {len(rs):4}  {six[0]:+7.3f} ± {six[1]:5.3f} "
              f"{flt[0]:+7.3f} ± {flt[1]:5.3f} {diff[0]:+7.3f} ± {diff[1]:5.3f}  {died[0]:5}/{died[1]:<5} {touch[0]:7.0f}/{touch[1]:<7.0f} "
              f"{blows[0]:6.1f}/{blows[1]:<6.1f}")


def split(groups):
    """The difference six legs less flat: from touching, from blows, the rest from the energy gained."""
    print(f"{'set':10} {'world':8} {'flat':6} {'diff':>8} {'touching':>9} {'blows':>8} {'energy':>8}")
    for (kind, world, flat), rs in sorted(groups.items()):
        d = np.mean([float(r["score"]) - float(r["flat_score"]) for r in rs])
        t = -np.mean([float(r.get("touch_price") or OLD_TOUCH) * (touching(r) - touching(r, "flat_")) for r in rs])
        # The starts' price (paid) where the row has it (forage2d.Contacts), else a blow's price a blow.
        b = -np.mean([float(r.get("blow_price") or OLD_BLOW) * (float(r.get("paid") or r["blows"]) - float(
            r.get("flat_paid") or r["flat_blows"])) for r in rs])
        print(f"{kind:10} {world:8} {flat:6} {d:+8.3f} {t:+9.3f} {b:+8.3f} {d - t - b:+8.3f}")


def verdict(bounds, lives):
    """The judge's verdict from judged's bounds (per flat and world: the measure's lower end, the blows a day's Poisson
    upper bound, the deaths and the arenas)."""
    shortest = min(lives)
    if shortest < WEEK:
        return f"no verdict: lives of {shortest:.0f} s, a verdict takes a week ({WEEK:.0f} s) or longer"
    mine = {k: v for k, v in bounds.items() if k[0] == "test"}
    if not mine:
        return "no verdict: no test arenas (worlds/test)"
    short = [f"{w} {f}" for (_, w, f), b in sorted(mine.items()) if b["n"] < VERDICT_ARENAS]
    if short:
        return f"no verdict: fewer than {VERDICT_ARENAS} arenas in {', '.join(short)}"
    bad = [f"{w} {f}" for (_, w, f), b in sorted(mine.items())
           if not (b["low"] > 0 and b["upper"] <= 1 and b["died"] == 0)]
    if bad:
        return f"not solved: {len(bad)} of {len(mine)} flats and worlds fail: {', '.join(bad)}"
    return f"solved: in all {len(mine)} flats and worlds"


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        sys.exit(__doc__)
    by_flat, by_set, lives = defaultdict(list), defaultdict(list), []
    for r in rows(paths):
        kind = arena_set(r)
        by_flat[(kind, r["world"], flat_name(r))].append(r)
        by_set[(kind, r["world"], "all")].append(r)
        lives.append(float(r.get("seconds") or 0.0))
    bounds = judged(by_flat)
    print()
    judged(by_set)
    print()
    table(by_flat)
    print()
    table(by_set)
    print()
    split(by_flat)
    print()
    split(by_set)
    print()
    print(verdict(bounds, lives))


if __name__ == "__main__":
    main()
