"""Compares runs of spider.deaths (experiment 159): for each world, each run's deaths by class over the flats that every
run has, and, against the first run, the arenas where a run dies and the first lives, and those where the first dies and
it lives, by class; then each run's mean energy score (the fitness column) and its difference from the first run's,
paired by arena (flat, world and seed), with its standard error, in each world and in both (experiment 164). Each run
is NAME=DIR with {f} in DIR for the flat; --png draws the deaths by class, a bar a run:

    python -m spider.deaths_compare exp144=runs/exp154/PWF8DKCRSMIFOD5KG35T-s1-{f}-k0 \\
        exp159=runs/exp159d/PWF8DKCRSMIFOD5KG35UT-s1-{f}-k0 --flats 1 3 4 5 --png images/exp159-deaths.png
"""
import argparse
import csv
import math
import os
import statistics
from collections import Counter

from spider.deaths import CLASSES

WORLDS = ("robust", "nominal")


def load(path):
    """deaths.tsv's rows by (world, seed)."""
    with open(os.path.join(path, "deaths.tsv")) as f:
        return {(r["world"], r["seed"]): r for r in csv.DictReader(f, delimiter="\t")}


def compare(runs, flats):
    """runs: [(name, DIR with {f})]. Returns the flats every run has, each run's deaths by world and class, and for each
    run and world the deaths where the first run lives (by its class) and the first run's deaths where it lives (by
    the first's class)."""
    done = [f for f in flats if all(os.path.exists(os.path.join(p.format(f=f), "deaths.tsv")) for _, p in runs)]
    data = {name: {f: load(p.format(f=f)) for f in done} for name, p in runs}
    first = data[runs[0][0]]
    counts, against = {}, {}
    for name, _ in runs:
        for f in done:
            if set(data[name][f]) != set(first[f]):
                raise SystemExit(f"{name}'s arenas in flat {f} differ from {runs[0][0]}'s")
        for world in WORLDS:
            mine = [(data[name][f][k], first[f][k]) for f in done for k in first[f] if k[0] == world]
            counts[name, world] = Counter(r["class"] for r, _ in mine if r["class"] != "lives")
            against[name, world] = (
                Counter(r["class"] for r, o in mine if r["class"] != "lives" and o["class"] == "lives"),
                Counter(o["class"] for r, o in mine if o["class"] != "lives" and r["class"] == "lives"))
    return done, counts, against


def energy(runs, done):
    """For each run and world ("both" for the two together): its mean energy score over the flats done, and the mean
    and standard error of its differences from the first run's in the same arenas (flat, world and seed)."""
    data = {name: {f: load(p.format(f=f)) for f in done} for name, p in runs}
    first = data[runs[0][0]]
    out = {}
    for name, _ in runs:
        for world in WORLDS + ("both",):
            pairs = [(float(data[name][f][k]["fitness"]), float(first[f][k]["fitness"]))
                     for f in done for k in first[f] if world in ("both", k[0])]
            diffs = [a - b for a, b in pairs]
            error = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else math.nan
            out[name, world] = statistics.fmean(a for a, _ in pairs), statistics.fmean(diffs), error
    return out


def line(counter):
    return f"{sum(counter.values()):3d} (" + ", ".join(f"{c} {counter[c]}" for c in CLASSES) + ")"


def draw(runs, done, counts, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"asleep": "tab:purple", "out of reach": "tab:red", "stuck": "tab:gray", "astray": "tab:orange"}
    fig, axes = plt.subplots(1, len(WORLDS), figsize=(3 + 1.6 * len(runs) * len(WORLDS), 4.4), sharey=True)
    for ax, world in zip(axes, WORLDS):
        bottom = [0] * len(runs)
        for c in CLASSES:
            h = [counts[name, world][c] for name, _ in runs]
            ax.bar(range(len(runs)), h, bottom=bottom, color=colours[c], label=c)
            bottom = [a + b for a, b in zip(bottom, h)]
        for i, b in enumerate(bottom):
            ax.text(i, b, str(b), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(runs)), [name for name, _ in runs], fontsize=8)
        ax.set_title(f"{world}, flats {', '.join(done)}", fontsize=10)
    axes[0].set_ylabel("deaths")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="NAME=DIR, {f} in DIR for the flat; the first is the reference")
    parser.add_argument("--flats", nargs="+", default=["1", "3", "4", "5"])
    parser.add_argument("--png", help="draw the deaths by class here")
    args = parser.parse_args()
    runs = [tuple(r.split("=", 1)) for r in args.runs]
    done, counts, against = compare(runs, args.flats)
    print(f"flats every run has: {', '.join(done) or 'none'}")
    if not done:
        return
    width = max(len(name) for name, _ in runs)
    for world in WORLDS:
        print(f"{world}:")
        for i, (name, _) in enumerate(runs):
            only, rev = against[name, world]
            print(f"  {name:<{width}} dies {line(counts[name, world])}" + (
                f"; where {runs[0][0]} lives {line(only)}; lives where {runs[0][0]} dies {line(rev)}" if i else ""))
    scores = energy(runs, done)
    for world in WORLDS + ("both",):
        print(f"energy, {world}:")
        for i, (name, _) in enumerate(runs):
            mean, diff, error = scores[name, world]
            print(f"  {name:<{width}} {mean:.3f}" + (f", {diff:+.3f} ± {error:.3f} paired with {runs[0][0]}" if i else ""))
    if args.png:
        draw(runs, done, counts, args.png)


if __name__ == "__main__":
    main()
