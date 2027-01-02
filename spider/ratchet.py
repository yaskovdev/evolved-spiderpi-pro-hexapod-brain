"""The ratchet's acceptance rule (AGENTS.md, task-and-progress.md 55b4fac): a change against the best system, paired
arena by arena on the same seeds in every flat and world (a cell), accepted only by the basis written before the run.

    python -m spider.ratchet BEST.tsv[+...] CHANGE.tsv[+...] --basis measure [--screened home:nominal,...]

The files are six legs' rows (spider.body3d teacher --each, pc/teacher.sh legs): seed, flat, world, score, lived, end
(0 lived to the end, 1 flat battery, 2 a fall), blows, seconds. Over the cells, weighted equally:

- the measure: the mean paired difference, its bounds from the cells' errors combined;
- deaths: the paired difference of the death share, Tango's score bounds (they do not collapse at zero discordant
  pairs), pooled over the cells (equal pairs in every cell);
- blows a day: the mean over the cells of the difference of the cells' rates (all blows over all time lived), its
  bounds a percentile bootstrap over pairs within cells (blows come in runs) and a permutation test swapping the arms
  within pairs on the same difference (a pooled Poisson test is no veto: with unequal time lived it tests another);
- time lived: the mean paired difference as a share of the life.

The basis (measure: its lower bound above 0; deaths or blows: the upper bound below 0, for blows the permutation
test's p below 0.05 too), or with --cell the basis in one cell (a cell that blocks the screen or failed the week).
Then the tolerances over all cells (deaths +1 point, blows +0.2 a day, the measure -0.2, time lived -1 % of the
life), and no cell's measure significantly lower, nor its deaths in a screened cell (Holm over the
cells). An early death must not pay: where the change dies earlier than the best system, a measure or blows basis
must hold also with the best system cut at that death (its measure, blows and time lived then, from its journal,
forage2d.run's; deaths are judged on the whole lives); without the journals such pairs leave it undetermined.
Too little data for a tolerance (its bound beyond it, its estimate within): undetermined, not accepted. Every bound
is one-sided 95 % (so the deaths' tolerance needs at least 268 pairs even with none dying: Tango's bound at no
discordant pair is z^2 / (n + z^2)).

Before it judges, the runs' provenance (the addendum, items 8 and 37): every seed the ratchet's (seeds.RATCHET to
seeds.VALIDATION), the same arenas on both sides, no arena twice, and each side one configuration and commit, the
two in the same world (its SPIDER_ settings) and length of life."""
import argparse
import csv
import math
import sys

import numpy as np
from scipy import optimize, stats

DAY = 86400.0
Z = stats.norm.ppf(0.95)  # every bound one-sided 95 %
TOLERANCE = dict(deaths=0.01, blows=0.2, measure=-0.2, lived=-0.01)
RESAMPLES = 10000
SEED = 20270101


def read(spec):
    rows = []
    for path in spec.split("+"):
        with open(path) as f:
            rows += list(csv.DictReader(f, delimiter="\t"))
    return rows


def cell_of(row):
    return row.get("flat", ""), row.get("world", "")


def pairs(best, change):
    """{cell: (best rows, change rows)} paired by seed, only seeds both ran."""
    index = {(cell_of(r), r["seed"]): r for r in best}
    out = {}
    for r in change:
        key = (cell_of(r), r["seed"])
        if key in index:
            a, b = out.setdefault(key[0], ([], []))
            a.append(index[key])
            b.append(r)
    return out


def world_of(row):
    return tuple(t for t in row.get("config", "").split() if t.startswith("SPIDER_")), row.get("seconds", "")


def provenance(best, change):
    """What keeps the two runs from being compared (the module's doc), as sentences; none: they can be."""
    from spider import seeds
    out = []
    for name, rows in (("best", best), ("change", change)):
        keys = [(cell_of(r), r["seed"]) for r in rows]
        if len(set(keys)) < len(keys):
            out.append(f"{name}: an arena twice")
        if len({(r.get("config", ""), r.get("commit", "")) for r in rows}) > 1:
            out.append(f"{name}: more than one configuration or commit")
        if any(seeds.use_of(int(r["seed"])) != "ratchet" for r in rows):
            out.append(f"{name}: seeds outside the ratchet's ({seeds.RATCHET} to {seeds.VALIDATION - 1})")
    if {(cell_of(r), r["seed"]) for r in best} != {(cell_of(r), r["seed"]) for r in change}:
        out.append("the two ran different arenas")
    if {world_of(r) for r in best} != {world_of(r) for r in change}:
        out.append("the two ran in different worlds or lengths of life")
    return out


def cut(row, time):
    """The row as its life stood at time, from its journal (None without one)."""
    from pathlib import Path

    from spider import forage2d
    if not row.get("journal") or not Path(row["journal"]).exists():
        return None
    lines = [x for x in forage2d.read_journal(row["journal"]) if x["time"] <= time + 1e-9]
    last = lines[-1] if lines else dict(measure=0.0, blows=0.0)
    return dict(row, score=str(last["measure"]), blows=str(last["blows"]), lived=str(time))


def cut_earlier(cells):
    """cells with the best system cut where the change died earlier (cut), the number of such pairs, and whether each
    had a journal."""
    out, earlier, whole = {}, 0, True
    for key, (best, change) in cells.items():
        mine = []
        for x, y in zip(best, change):
            if float(y["lived"]) < float(x["lived"]) and died([y])[0]:
                earlier += 1
                c = cut(x, float(y["lived"]))
                whole &= c is not None
                mine.append(c or x)
            else:
                mine.append(x)
        out[key] = (mine, change)
    return out, earlier, whole


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def died(rows):
    return np.array([float(r.get("end", r.get("died", 0))) != 0 for r in rows])


def measure(cells):
    """The mean over the cells of the paired difference of the score, with its one-sided 95 % bounds."""
    means, variances = [], []
    for a, b in cells.values():
        d = column(b, "score") - column(a, "score")
        means.append(d.mean())
        variances.append(d.var(ddof=1) / len(d) if len(d) > 1 else np.inf)
    mean, se = float(np.mean(means)), math.sqrt(sum(variances)) / len(means)
    return mean, mean - Z * se, mean + Z * se


def lived(cells):
    means, variances = [], []
    for a, b in cells.values():
        d = (column(b, "lived") - column(a, "lived")) / column(a, "seconds")
        means.append(d.mean())
        variances.append(d.var(ddof=1) / len(d) if len(d) > 1 else np.inf)
    mean, se = float(np.mean(means)), math.sqrt(sum(variances)) / len(means)
    return mean, mean - Z * se, mean + Z * se


def tango(worse, better, n):
    """Tango's score bounds (each one-sided 95 %) of a paired difference of shares: worse pairs where only the change had it,
    better where only the best system had it, of n."""
    def z(delta):
        # The restricted maximum likelihood of the share of "better" pairs at the difference delta.
        low, high = max(0.0, -delta), (1 - delta) / 2
        if high - low < 1e-12:
            p = low
        else:
            nll = lambda p: -(worse * math.log(max(p + delta, 1e-300)) + better * math.log(max(p, 1e-300))
                              + (n - worse - better) * math.log(max(1 - 2 * p - delta, 1e-300)))
            p = optimize.minimize_scalar(nll, bounds=(low, high), method="bounded",
                                         options=dict(xatol=1e-12)).x
        variance = n * (2 * p + delta - delta ** 2)
        return (worse - better - n * delta) / math.sqrt(max(variance, 1e-300))

    estimate = (worse - better) / n
    lower = optimize.brentq(lambda d: z(d) - Z, -1 + 1e-12, estimate) if z(-1 + 1e-12) > Z else -1.0
    upper = optimize.brentq(lambda d: z(d) + Z, estimate, 1 - 1e-12) if z(1 - 1e-12) < -Z else 1.0
    return estimate, lower, upper


def deaths(cells):
    worse = better = n = 0
    for a, b in cells.values():
        da, db = died(a), died(b)
        worse += int((db & ~da).sum())
        better += int((da & ~db).sum())
        n += len(a)
    return tango(worse, better, n)


def blow_rate(blows, lived):
    return blows.sum() / max(lived.sum(), 1e-9) * DAY


def blows_statistic(cells, swap=None, take=None):
    diffs = []
    for k, (a, b) in enumerate(cells.values()):
        ba, bb, la, lb = column(a, "blows"), column(b, "blows"), column(a, "lived"), column(b, "lived")
        if take is not None:
            ba, bb, la, lb = ba[take[k]], bb[take[k]], la[take[k]], lb[take[k]]
        if swap is not None:
            s = swap[k]
            ba, bb, la, lb = np.where(s, bb, ba), np.where(s, ba, bb), np.where(s, lb, la), np.where(s, la, lb)
        diffs.append(blow_rate(bb, lb) - blow_rate(ba, la))
    return float(np.mean(diffs))


def blows(cells, resamples=RESAMPLES, seed=SEED):
    """The blows a day's difference over the cells, its bootstrap's one-sided 95 % bounds (pairs resampled within cells) and
    the permutation test's one-sided p-values (the change fewer, the change more)."""
    rng = np.random.default_rng(seed)
    observed = blows_statistic(cells)
    sizes = [len(a) for a, _ in cells.values()]
    boot = np.array([blows_statistic(cells, take=[rng.integers(0, m, m) for m in sizes]) for _ in range(resamples)])
    perm = np.array([blows_statistic(cells, swap=[rng.random(m) < 0.5 for m in sizes]) for _ in range(resamples)])
    fewer = (1 + (perm <= observed + 1e-12).sum()) / (resamples + 1)
    more = (1 + (perm >= observed - 1e-12).sum()) / (resamples + 1)
    low, high = np.percentile(boot, [5, 95])
    return observed, float(low), float(high), float(fewer), float(more)


def holm(p, alpha=0.05):
    """Which of the p-values Holm's procedure rejects."""
    order = np.argsort(p)
    out = np.zeros(len(p), bool)
    for rank, i in enumerate(order):
        if p[i] > alpha / (len(p) - rank):
            break
        out[i] = True
    return out


def vetoes(cells, screened):
    """The cells whose measure is significantly lower (one-sided paired t), and the screened cells whose deaths are
    significantly higher (one-sided exact test on the discordant pairs), each with Holm's correction over its cells."""
    names = list(cells)
    p = []
    for a, b in cells.values():
        d = column(b, "score") - column(a, "score")
        p.append(stats.ttest_1samp(d, 0.0, alternative="less").pvalue if len(d) > 1 and d.std() > 0 else
                 (0.0 if len(d) > 1 and d.mean() < 0 else 1.0))
    lower = [names[i] for i in np.flatnonzero(holm(np.array(p)))]
    dp, dnames = [], []
    for name in names:
        if name in screened:
            a, b = cells[name]
            da, db = died(a), died(b)
            worse, better = int((db & ~da).sum()), int((da & ~db).sum())
            dp.append(stats.binomtest(worse, worse + better, 0.5, alternative="greater").pvalue
                      if worse + better else 1.0)
            dnames.append(name)
    more = [dnames[i] for i in np.flatnonzero(holm(np.array(dp)))] if dp else []
    return lower, more


def judge(best, change, basis, screened=(), cell=None, resamples=RESAMPLES, seed=SEED):
    """The rule's decision ("accepted", "rejected" or "undetermined") and what it rests on."""
    cells = pairs(best, change)
    if not cells:
        raise ValueError("no pairs: the runs share no seed in any cell")
    sizes = {len(a) for a, _ in cells.values()}
    if basis in ("deaths", "blows") and len(sizes) > 1:
        raise ValueError(f"the basis {basis} needs equal pairs in every cell, not {sorted(sizes)}")
    found = dict(measure=measure(cells), deaths=deaths(cells), blows=blows(cells, resamples, seed),
                 lived=lived(cells))
    if cell is not None:
        if cell not in cells:
            raise ValueError(f"no pairs in the cell {cell}")
        one = {cell: cells[cell]}
        found["basis"] = dict(measure=measure, deaths=deaths, blows=lambda c: blows(c, resamples, seed))[basis](one)
    else:
        found["basis"] = found[basis]
    def meets(b):
        return b[1] > 0 if basis == "measure" else (b[2] < 0 and (basis != "blows" or b[3] < 0.05))

    met = meets(found["basis"])
    cut_cells, earlier, journals = cut_earlier(cells)
    if earlier and basis in ("measure", "blows") and journals:
        on = {cell: cut_cells[cell]} if cell is not None else cut_cells
        found["cut"] = dict(measure=measure, blows=lambda c: blows(c, resamples, seed))[basis](on)
        met &= meets(found["cut"])
    # Each tolerance: (its bound within, its estimate beyond).
    checks = dict(deaths=(found["deaths"][2] <= TOLERANCE["deaths"], found["deaths"][0] > TOLERANCE["deaths"]),
                  blows=(found["blows"][2] <= TOLERANCE["blows"], found["blows"][0] > TOLERANCE["blows"]),
                  measure=(found["measure"][1] >= TOLERANCE["measure"], found["measure"][0] < TOLERANCE["measure"]),
                  lived=(found["lived"][1] >= TOLERANCE["lived"], found["lived"][0] < TOLERANCE["lived"]))
    lower, more = vetoes(cells, set(screened))
    found.update(met=met, checks=checks, lower=lower, more_deaths=more, earlier=earlier,
                 pairs=sum(len(x) for x, _ in cells.values()))
    if not met or lower or more or any(beyond for _, beyond in checks.values()):
        decision = "rejected"
    elif not all(within for within, _ in checks.values()) or (earlier and basis in ("measure", "blows")
                                                               and not journals):
        decision = "undetermined"
    else:
        decision = "accepted"
    return decision, found


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("best")
    p.add_argument("change")
    p.add_argument("--basis", required=True, choices=("measure", "deaths", "blows"))
    p.add_argument("--screened", default="", help="cells that passed the screen, flat:world,...")
    p.add_argument("--cell", help="the basis in this cell only, flat:world")
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    args = p.parse_args(argv)
    screened = [tuple(c.split(":")) for c in args.screened.split(",") if c]
    best, change = read(args.best), read(args.change)
    wrong = provenance(best, change)
    if wrong:
        sys.exit("cannot compare: " + "; ".join(wrong))
    decision, found = judge(best, change, args.basis, screened, tuple(args.cell.split(":")) if args.cell else None,
                            args.resamples)
    print(f"pairs {found['pairs']}, basis {args.basis}{' in ' + args.cell if args.cell else ''}: "
          + " ".join(f"{x:+.4f}" for x in found["basis"]))
    for name in ("measure", "deaths", "blows", "lived"):
        print(f"{name:8} " + " ".join(f"{x:+.4f}" for x in found[name][:3])
              + f"  within tolerance {found['checks'][name][0]}")
    print(f"blows' permutation p (fewer, more): {found['blows'][3]:.4f} {found['blows'][4]:.4f}")
    print(f"cells significantly lower: {found['lower']}; screened cells with more deaths: {found['more_deaths']}; "
          f"pairs where the change died earlier: {found['earlier']}")
    if "cut" in found:
        print(f"basis with the best system cut at those deaths: " + " ".join(f"{x:+.4f}" for x in found["cut"]))
    print(decision)


if __name__ == "__main__":
    sys.exit(main())
