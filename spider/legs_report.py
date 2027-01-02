"""
Sums up body3d teacher --each tables (pc/teacher.sh legs) by the judge (AGENTS.md, task-and-progress.md): for each
arena set, world and flat, the measure (score on six legs: net energy in batteries less the contacts' price) with its
95 % interval over the arenas (Student's t) and the blows a day (pooled: all the lives' blows over all the days they
lived) with the exact one-sided 95 % Poisson upper bound; the same arenas in the flat world beside it, the deaths, the
seconds touching awake and the falls; the difference six legs less flat split into what the touching costs, what the
blows cost (at each row's touch_price and blow_price) and the rest, the energy. The sets: test (flats in
worlds/test), validation (the training flats' arenas from seed 3000000) and training.

A set is judged whole or not at all (the addendum, item 8): every flat of its kind (training and validation: home and
1 to 19; test: every flat in worlds/test) in both worlds, the same arenas in each (the same run of seeds.cell_seed's
k from the same first), no arena twice, no training seed (below seeds.TRAIN_END), and one configuration of the judge
and the brain and one commit (body3d teacher's config and commit columns), which the report prints. Otherwise it
stops, or with --partial (diagnosis) reports without screening or verdict.

The screening, on validation's 2-hour lives (task-and-progress.md): in every flat and world the measure's 95 % lower
bound above 0 and no death, the blows a day pooled over all of them (all the blows over all the time lived) at most 1.

The verdict, only on the test and on lives of a week (604800 s) or longer: solved when in every flat and world apart,
each with all its 16 arenas, none died, the measure's 95 % interval lies above 0 and the blows a day's upper bound is at
most 1 by both: the exact one-sided 95 % Poisson bound over the cell's lives and a percentile bootstrap over its weeks
(RESAMPLES, SEED: blows come in runs). On shorter lives, or fewer arenas, there is none. Every report with test arenas
is a use of the test, appended to TEST_USES with its number.

    python -m spider.legs_report [--partial] runs/exp465/*.tsv
"""
import argparse
import datetime
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from spider import seeds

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
RESAMPLES, SEED = 10000, 20270101
TEST_USES = Path("runs/test-uses.tsv")
TRAINING_FLATS = ("home", *map(str, range(1, seeds.TRAIN_FLATS + 1)))


def arena_set(row):
    if Path(row["flat"]).parent.name == "test":
        return "test"
    return "validation" if int(row["seed"]) >= VALIDATION else "training"


def flat_name(row):
    return Path(row["flat"]).stem.replace("flat", "home") if row["flat"] else "square"


def test_flats():
    return tuple(sorted((p.stem for p in Path("worlds/test").glob("*.json")), key=int))


def problems(rows):
    """What keeps rows from being judged as a whole (the module's doc), as sentences; none: a whole set."""
    out = []
    configs = {(r.get("config", ""), r.get("commit", ""), r.get("brain", "")) for r in rows}
    if len(configs) > 1:
        out.append(f"{len(configs)} configurations or commits or brains mixed")
    if any(c.endswith("+") for _, c, _ in configs):
        out.append("run from code with changes not committed")
    seen, cells = set(), defaultdict(list)
    for r in rows:
        key = (flat_name(r), r["world"], int(r["seed"]))
        if key in seen:
            out.append(f"arena {key[2]} of {key[0]} {key[1]} twice")
        seen.add(key)
        if int(r["seed"]) < seeds.TRAIN_END:
            out.append(f"arena {key[2]} of {key[0]} {key[1]} is a training seed")
        cells[(arena_set(r), key[0], key[1])].append(key[2])
    for kind in sorted({k for k, _, _ in cells}):
        flats = test_flats() if kind == "test" else TRAINING_FLATS
        missing = [f"{f} {w}" for f in flats for w in seeds.WORLDS if (kind, f, w) not in cells]
        if missing:
            out.append(f"{kind}: no arenas in {', '.join(missing)}")
        use = "validation" if kind == "validation" else "ratchet"
        runs = set()
        for (k, flat, world), got in cells.items():
            if k != kind:
                continue
            try:
                first = seeds.cell_seed(use, f"t{flat}" if kind == "test" else flat, world, 0)
            except ValueError as e:
                out.append(f"{kind} {flat} {world}: {e}")
                continue
            ks = sorted(s - first for s in got)
            runs.add((ks[0], len(ks)))
            if ks != list(range(ks[0], ks[0] + len(ks))) or not 0 <= ks[0] < seeds.CELL:
                out.append(f"{kind} {flat} {world}: its arenas are not the cell's run of seeds")
        if len(runs) > 1:
            out.append(f"{kind}: the cells ran different arenas (first k and count: {sorted(runs)})")
    return list(dict.fromkeys(out))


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


def week_upper(rows, resamples=RESAMPLES, seed=SEED):
    """The one-sided 95 % upper bound of the blows a day by a percentile bootstrap over the lives (a unit each: blows
    come in runs, which Poisson's bound underrates), the pooled rate of each resample."""
    c = np.array([float(r["blows"]) for r in rows])
    t = np.array([float(r["lived"]) for r in rows])
    pick = np.random.default_rng(seed).integers(0, len(c), (resamples, len(c)))
    return float(np.percentile(c[pick].sum(1) / np.maximum(t[pick].sum(1), 1e-9), 95) * DAY)


def energy(row):
    """The raw energy (net, offspring in) before the contacts' price: the measure with what they cost added back."""
    return float(row["score"]) + float(row.get("touch_price") or OLD_TOUCH) * touching(row) + \
        float(row.get("blow_price") or OLD_BLOW) * float(row.get("paid") or row["blows"])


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
    print(f"{'set':10} {'world':8} {'flat':6} {'n':>4}  {'measure (95 %)':>24} {'energy':>7} {'blows a day (95 %)':>24} "
          f"{'upper':>6} {'weeks':>6} {'hit':>4} {'touch s':>8} {'died':>5} {'fell':>4}")
    out = {}
    for key, rs in sorted(groups.items()):
        m = mean_ci([float(r["score"]) for r in rs])
        b = blows_a_day(rs)
        weeks = week_upper(rs)
        died = sum(int(r["died"]) for r in rs)
        out[key] = {"low": m[0] - m[1], "upper": b[2], "weeks": weeks, "died": died, "n": len(rs), "rate": b[0]}
        print(f"{key[0]:10} {key[1]:8} {key[2]:6} {len(rs):4}  {m[0]:+8.3f} [{m[0] - m[1]:+6.3f}, {m[0] + m[1]:+6.3f}] "
              f"{np.mean([energy(r) for r in rs]):+7.3f} "
              f"{b[0]:8.2f} [{b[0] - b[1]:6.2f}, {b[0] + b[1]:6.2f}] {b[2]:6.2f} {weeks:6.2f} "
              f"{sum(float(r['blows']) > 0 for r in rs):4} "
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
           if not (b["low"] > 0 and b["upper"] <= 1 and b["weeks"] <= 1 and b["died"] == 0)]
    if bad:
        return f"not solved: {len(bad)} of {len(mine)} flats and worlds fail: {', '.join(bad)}"
    return f"solved: in all {len(mine)} flats and worlds"


def screening(bounds, pooled, lives):
    """The screening's verdict (the module's doc) on validation from judged's bounds per flat and world and pooled over
    them all."""
    mine = {k: v for k, v in bounds.items() if k[0] == "validation"}
    if not mine:
        return "no screening: no validation arenas"
    if max(lives) > 7200:
        return f"no screening: lives of {max(lives):.0f} s, the screening's are 2 hours (7200 s)"
    bad = [f"{w} {f}" for (_, w, f), b in sorted(mine.items()) if not (b["low"] > 0 and b["died"] == 0)]
    rate = pooled[("validation", "all", "all")]["rate"]
    return (f"screening {'passed' if not bad and rate <= 1 else 'failed'}: "
            f"{len(mine) - len(bad)} of {len(mine)} flats and worlds with the measure above 0 and no death"
            f"{' (failing: ' + ', '.join(bad) + ')' if bad else ''}; {rate:.2f} blows a day over all (at most 1)")


def record_use(rows, paths, said):
    """Appends this report's use of the test to TEST_USES and returns its number."""
    mine = [r for r in rows if arena_set(r) == "test"]
    number = len(TEST_USES.read_text().splitlines()) if TEST_USES.exists() else 1
    TEST_USES.parent.mkdir(parents=True, exist_ok=True)
    new = not TEST_USES.exists()
    with open(TEST_USES, "a") as f:
        if new:
            f.write("when\tarenas\tseconds\tseeds\tcommit\tfiles\tverdict\n")
        f.write("\t".join([datetime.datetime.now().isoformat(timespec="seconds"), str(len(mine)),
                           str(max(float(r.get("seconds") or 0) for r in mine)),
                           f"{min(int(r['seed']) for r in mine)}-{max(int(r['seed']) for r in mine)}",
                           mine[0].get("commit", ""), " ".join(map(str, paths)), said]) + "\n")
    return number


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partial", action="store_true", help="report a set that is not whole (diagnosis): no screening "
                   "or verdict")
    p.add_argument("tables", nargs="+")
    a = p.parse_args(argv)
    paths = a.tables
    every = list(rows(paths))
    wrong = problems(every)
    if wrong and not a.partial:
        sys.exit("not a whole set (--partial for a diagnosis):\n  " + "\n  ".join(wrong))
    for c in sorted({(r.get("brain", ""), r.get("commit", ""), r.get("config", "")) for r in every}):
        print(f"brain {c[0] or '?'}, commit {c[1] or '?'}: {c[2] or '(not recorded)'}")
    print()
    by_flat, by_set, by_all, lives = defaultdict(list), defaultdict(list), defaultdict(list), []
    for r in every:
        kind = arena_set(r)
        by_flat[(kind, r["world"], flat_name(r))].append(r)
        by_set[(kind, r["world"], "all")].append(r)
        by_all[(kind, "all", "all")].append(r)
        lives.append(float(r.get("seconds") or 0.0))
    bounds = judged(by_flat)
    print()
    judged(by_set)
    print()
    pooled = judged(by_all)
    print()
    if all("flat_score" in r for r in every):  # a week has no flat-world run beside
        table(by_flat)
        print()
        table(by_set)
        print()
        split(by_flat)
        print()
        split(by_set)
        print()
    if wrong:
        print("partial set: " + "; ".join(wrong))
        return
    print(screening(bounds, pooled, lives))
    said = verdict(bounds, lives)
    print(said)
    if any(arena_set(r) == "test" for r in every):
        print(f"use {record_use(every, paths, said)} of the test ({TEST_USES})")


if __name__ == "__main__":
    main()
