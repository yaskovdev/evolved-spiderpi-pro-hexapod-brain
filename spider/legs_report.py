"""
Sums up body3d teacher --each tables (pc/teacher.sh legs): for each flat, world and arena set (training, seeds from
2000000; held out, from 3000000) the mean score on six legs and on the same arenas flat, with 95 % intervals over the
arenas, the deaths, the seconds touching, the blows and the falls, then the same over all flats and whether every flat's
mean on six legs is above 0 (task-and-progress.md's "solved", on these lives' length). The difference six legs less
flat is split into what the touching costs (--collision 0.01 a second, 0.001 a battery at --life 600), what the blows
cost (--hit 1, 0.1 a battery each at most: slower ones less) and the rest, the energy:

    python -m spider.legs_report runs/exp465/*.tsv
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ("score", "died", "touching", "blows", "dockings")


def rows(paths):
    for path in paths:
        with open(path) as f:
            yield from csv.DictReader(f, delimiter="\t")


def arena_set(seed):
    return "held out" if int(seed) >= 3_000_000 else "training"


def mean_ci(values):
    a = np.asarray(values, float)
    return a.mean(), (1.96 * a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan"))


def table(groups):
    print(f"{'set':9} {'world':8} {'flat':6} {'n':>4}  {'score 6 legs':>15} {'score flat':>15} {'diff':>15}  "
          f"{'died 6/flat':>11} {'touch s 6/flat':>15} {'blows 6/flat':>13} {'fell':>4}")
    for (kind, world, flat), rs in sorted(groups.items()):
        six = mean_ci([float(r["score"]) for r in rs])
        flt = mean_ci([float(r["flat_score"]) for r in rs])
        diff = mean_ci([float(r["score"]) - float(r["flat_score"]) for r in rs])
        died = sum(int(r["died"]) for r in rs), sum(int(r["flat_died"]) for r in rs)
        touch = np.mean([float(r["touching"]) for r in rs]), np.mean([float(r["flat_touching"]) for r in rs])
        blows = np.mean([float(r["blows"]) for r in rs]), np.mean([float(r["flat_blows"]) for r in rs])
        fell = sum(int(r["fell"]) for r in rs)
        print(f"{kind:9} {world:8} {flat:6} {len(rs):4}  {six[0]:+7.3f} ± {six[1]:5.3f} {flt[0]:+7.3f} ± {flt[1]:5.3f} "
              f"{diff[0]:+7.3f} ± {diff[1]:5.3f}  {died[0]:5}/{died[1]:<5} {touch[0]:7.0f}/{touch[1]:<7.0f} "
              f"{blows[0]:6.1f}/{blows[1]:<6.1f} {fell:4}")


def split(groups):
    """The difference six legs less flat: from touching, from blows (at most), the rest from the energy gained."""
    print(f"{'set':9} {'world':8} {'flat':6} {'diff':>8} {'touching':>9} {'blows':>8} {'energy':>8}")
    for (kind, world, flat), rs in sorted(groups.items()):
        d = np.mean([float(r["score"]) - float(r["flat_score"]) for r in rs])
        t = -0.001 * np.mean([float(r["touching"]) - float(r["flat_touching"]) for r in rs])
        b = -0.1 * np.mean([float(r["blows"]) - float(r["flat_blows"]) for r in rs])
        print(f"{kind:9} {world:8} {flat:6} {d:+8.3f} {t:+9.3f} {b:+8.3f} {d - t - b:+8.3f}")


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        sys.exit(__doc__)
    by_flat, by_set = defaultdict(list), defaultdict(list)
    for r in rows(paths):
        flat = Path(r["flat"]).stem.replace("flat", "home")
        kind = arena_set(r["seed"])
        by_flat[(kind, r["world"], flat)].append(r)
        by_set[(kind, r["world"], "all")].append(r)
    table(by_flat)
    print()
    table(by_set)
    print()
    split(by_flat)
    print()
    split(by_set)
    print()
    for (kind, world), flats in sorted({(k, w): None for k, w, _ in by_flat}.items()):
        means = {f: np.mean([float(r["score"]) for r in rs]) for (k, w, f), rs in by_flat.items()
                 if (k, w) == (kind, world)}
        worst = min(means, key=means.get)
        print(f"{kind}, {world}: {sum(m > 0 for m in means.values())} of {len(means)} flats above 0 on six legs, "
              f"worst {worst} {means[worst]:+.3f}: {'solved' if all(m > 0 for m in means.values()) else 'not solved'}")


if __name__ == "__main__":
    main()
