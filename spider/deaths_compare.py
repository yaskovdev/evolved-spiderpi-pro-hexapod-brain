"""Compares runs of spider.deaths (experiment 159): for each world, each run's deaths by class over the flats that every
run has, and, against the first run, the arenas where a run dies and the first lives, and those where the first dies and
it lives, by class, and the deaths cut off from what the robot had not looked at (cut; issue 58), and of those the
sealed, with less than SEALED of the floor seen (experiment 181; the rest died in a flat looked over); then each run's
mean energy score (the fitness column) and its difference from the first run's, paired by arena (flat, world and seed),
with its standard error, in each world and in both (experiment 164); then, over the arenas where a run and the first
both live, how much of that difference they hold and where it went: the differences in the whole-life columns both runs
have (meals, metres walked, energy taken and spent, the chargers' store left, time asleep, floor seen, touching and
blows; experiment 170's flat 7); in runs whose rows have spider.deaths'
STORE, also the energy with the chargers' store kept (issue 54) in both worlds. Each run is NAME=DIR with {f} in DIR for
the flat; DIR may be several, comma-separated (a pupil's seeds, on the same arenas), taken as one: their deaths add up
and their energy is their mean in each arena (experiment 165), and the deaths where the first run lives and where both
live are told only between single runs. The robust world's deaths are told by the band of the arena's forward gain too
(BANDS; experiment 187: knowing every plate saves nearly every death but the slow robots'), and over the arenas where
the robot is not slow (the robust world's from the second band up, and the nominal world's) each run's deaths and its
energy paired with the first's (experiment 188). The deaths paired by arena with the first run's, in each world, in
both and where the robot is not slow, are the arenas where a run dies and the first lives less those where it lives
and the first dies, with the square root of their sum for its error (McNemar's; experiment 190). --png draws the
deaths by class, a bar a run, and each run's energy against the first's in both worlds, with twice its error:

    python -m spider.deaths_compare exp144=runs/exp154/PWF8DKCRSMIFOD5KG35T-s1-{f}-k0 \\
        exp159=runs/exp159d/PWF8DKCRSMIFOD5KG35UT-s1-{f}-k0 --flats 1 3 4 5 --png images/exp159-deaths.png
"""
import argparse
import csv
import math
import os
import statistics
from collections import Counter

from spider.deaths import CLASSES, LIFE_STATS, STORE

WORLDS = ("robust", "nominal")
# deaths.tsv's columns of an arena's whole life (spider.deaths' lifelong and LIFE_STATS), in runs since 2026-12-22.
LIFE = ("meals", "walked_life") + LIFE_STATS
# A death cut off with less of the floor seen than this had a part of its flat sealed off (experiment 181: a band of
# cells looked at through a doorway but never held free); with more, it had looked over its flat and not read a tag.
SEALED = 0.95
# Bands of the robust world's forward gain, the arena's (spider.world2d.robust_sensor; 1 is the real robot on the
# parquet), by their lower bounds: below 0.7 the robot dies about as often knowing every plate (experiment 187).
BANDS = (0.0, 0.7, 1.0)


def load(path):
    """deaths.tsv's rows by (world, seed)."""
    with open(os.path.join(path, "deaths.tsv")) as f:
        return {(r["world"], r["seed"]): r for r in csv.DictReader(f, delimiter="\t")}


def members(dirs):
    """A run's DIRs: one, or several comma-separated taken as one."""
    return dirs.split(",")


def gather(runs, flats):
    """The flats every DIR of every run has, and each run's deaths.tsv rows by flat, a dict a DIR."""
    done = [f for f in flats if all(os.path.exists(os.path.join(d.format(f=f), "deaths.tsv"))
                                    for _, p in runs for d in members(p))]
    data = {name: {f: [load(d.format(f=f)) for d in members(p)] for f in done} for name, p in runs}
    first = data[runs[0][0]]
    for name, _ in runs:
        for f in done:
            if any(set(rows) != set(first[f][0]) for rows in data[name][f]):
                raise SystemExit(f"{name}'s arenas in flat {f} differ from {runs[0][0]}'s")
    return done, data


def compare(runs, flats):
    """runs: [(name, DIR with {f})]. Returns the flats every run has, each run's deaths by world and class (added up
    over its DIRs), and for each single run and world, against a single first run, the deaths where the first run
    lives (by its class) and the first run's deaths where it lives (by the first's class); None if either is several."""
    done, data = gather(runs, flats)
    first = data[runs[0][0]]
    counts, against = {}, {}
    for name, p in runs:
        single = len(members(p)) == 1 and len(members(runs[0][1])) == 1
        for world in WORLDS:
            keys = [(f, k) for f in done for k in first[f][0] if k[0] == world]
            counts[name, world] = Counter(rows[k]["class"] for f, k in keys for rows in data[name][f]
                                          if rows[k]["class"] != "lives")
            mine = [(data[name][f][0][k], first[f][0][k]) for f, k in keys]
            against[name, world] = (
                Counter(r["class"] for r, o in mine if r["class"] != "lives" and o["class"] == "lives"),
                Counter(o["class"] for r, o in mine if o["class"] != "lives" and r["class"] == "lives")) \
                if single else None
    return done, counts, against


def paired(runs, done, keep=None):
    """For each single run against a single first run, over the arenas where keep(flat, (world, seed)) holds (every
    arena if None): those where it dies and the first lives, and those where it lives and the first dies. Their
    difference is the difference in deaths, and the square root of their sum its standard error: the arenas where both
    die or both live tell nothing of which dies more. None for a run of several DIRs."""
    done, data = gather(runs, done)
    first = data[runs[0][0]]
    out = {}
    for name, p in runs[1:]:
        if len(members(p)) > 1 or len(members(runs[0][1])) > 1:
            out[name] = None
            continue
        pairs = [(data[name][f][0][k]["class"] == "lives", o["class"] == "lives") for f in done
                 for k, o in first[f][0].items() if keep is None or keep(f, k)]
        out[name] = (sum(not mine and theirs for mine, theirs in pairs),
                     sum(mine and not theirs for mine, theirs in pairs))
    return out


def net(dies, lives):
    """The deaths paired by arena, from paired()'s counts: their difference, ± the square root of their sum."""
    return f"{dies - lives:+d} ± {math.sqrt(dies + lives):.1f}"


def energy(runs, done, kept=False, only=None):
    """For each run and world ("both" for the two together): its mean energy score over the flats done, and the mean
    and standard error of its differences from the first run's in the same arenas (flat, world and seed); a run of
    several DIRs scores their mean in each arena. With kept, the energy with the chargers' store kept (issue 54): the
    fitness plus the store left as the life ended less the store at the start (STORE); None if a row lacks them. With
    only, a set of (flat, (world, seed)), over those arenas alone (a world with none of them is left out)."""
    done, data = gather(runs, done)
    first = data[runs[0][0]]
    out = {}
    if kept and not all(r.get(c) for name, _ in runs for f in done for rows in data[name][f] for r in rows.values()
                        for c in STORE):
        return None

    def score(rows, k):
        return statistics.fmean(float(r[k]["fitness"]) + (float(r[k]["left_life"]) - float(r[k]["stocked"])
                                                          if kept else 0.0) for r in rows)

    for name, _ in runs:
        for world in WORLDS + ("both",):
            pairs = [(score(data[name][f], k), score(first[f], k)) for f in done for k in first[f][0]
                     if world in ("both", k[0]) and (only is None or (f, k) in only)]
            if not pairs:
                continue
            diffs = [a - b for a, b in pairs]
            error = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else math.nan
            out[name, world] = statistics.fmean(a for a, _ in pairs), statistics.fmean(diffs), error
    return out


def both_live(runs, done):
    """For each single run after a single first one, over the arenas (both worlds) where both live: how many of how
    many, how much of its mean energy difference from the first run's they hold, and in each of deaths.tsv's whole-life
    columns (LIFE) that both runs have in all of them, the mean and standard error of its difference from the first's:
    where the energy went. None for a run of several DIRs, or after a first run of several."""
    done, data = gather(runs, done)
    first = data[runs[0][0]]
    out = {}
    for name, p in runs[1:]:
        if len(members(p)) > 1 or len(members(runs[0][1])) > 1:
            out[name] = None
            continue
        pairs = [(data[name][f][0][k], first[f][0][k]) for f in done for k in first[f][0]]
        both = [(r, o) for r, o in pairs if r["class"] == "lives" and o["class"] == "lives"]
        held = sum(float(r["fitness"]) - float(o["fitness"]) for r, o in both) / len(pairs)
        columns = {}
        for c in LIFE:
            diffs = [float(r[c]) - float(o[c]) for r, o in both if r.get(c) and o.get(c)]
            if len(diffs) == len(both) > 1:
                columns[c] = statistics.fmean(diffs), statistics.stdev(diffs) / math.sqrt(len(diffs))
        out[name] = len(both), len(pairs), held, columns
    return out


def cut(runs, done):
    """For each run and world: its deaths cut off from what it had not looked at (issue 58), by class: no frontier left
    over the floor its map held free (deaths.tsv's frontier inf) while one over floor it did not hold free was
    (frontier_loose finite), as when the band of cells looked at through a doorway but never held free sealed it
    (experiment 181); None for a run whose deaths lack the columns (a brain without the frontier). If its deaths have
    the floor seen (seen), also (run, world, "sealed"): those of them with less than SEALED of the floor seen."""
    done, data = gather(runs, done)
    out = {}
    for name, _ in runs:
        rows = [r for f in done for d in data[name][f] for r in d.values() if r["class"] != "lives"]
        if not all(r.get("frontier") and r.get("frontier_loose") for r in rows):
            out[name] = None
            continue
        for world in WORLDS:
            severed = [r for r in rows
                       if r["world"] == world and r["frontier"] == "inf" and r["frontier_loose"] != "inf"]
            out[name, world] = Counter(r["class"] for r in severed)
            if all(r.get("seen") for r in rows):
                out[name, world, "sealed"] = Counter(r["class"] for r in severed if float(r["seen"]) < SEALED)
        out[name] = True
    return out


def band_name(i):
    return f"below {BANDS[1]:g}" if i == 0 else f"{BANDS[i]:g} and above" if i == len(BANDS) - 1 \
        else f"{BANDS[i]:g} to {BANDS[i + 1]:g}"


def banding(keys):
    """Each robust arena's band of forward gain, an index into BANDS (from its seed), by its (flat, (world, seed))."""
    from spider.world2d import robust_sensor

    seeds = sorted({int(k[1]) for _, k in keys})
    gain = dict(zip(seeds, robust_sensor(seeds)[:, 6])) if seeds else {}  # the row's turn, forward and side gains: 5-7
    return {(f, k): sum(gain[int(k[1])] >= low for low in BANDS[1:]) for f, k in keys}


def bands(runs, done):
    """For each run and band of the robust world's forward gain (BANDS, from each arena's seed): its deaths there by
    class (added up over its DIRs), and for each band how many arenas it holds."""
    done, data = gather(runs, done)
    first = data[runs[0][0]]
    band = banding([(f, k) for f in done for k in first[f][0] if k[0] == "robust"])
    keys = list(band)
    out = {"arenas": Counter(band.values())}
    for name, _ in runs:
        for i in range(len(BANDS)):
            out[name, i] = Counter(rows[k]["class"] for f, k in keys if band[f, k] == i for rows in data[name][f]
                                   if rows[k]["class"] != "lives")
    return out


def not_slow(runs, done):
    """Over the arenas where the robot is not slow (the robust world's from the second band of forward gain up, and
    the nominal world's; experiment 187: below, it dies about as often knowing every plate): how many arenas, each
    run's deaths there by class (added up over its DIRs), its energy there as energy() tells it in both worlds, and its
    deaths there paired with the first's as paired() tells them (None for the first run)."""
    done, data = gather(runs, done)
    first = data[runs[0][0]]
    band = banding([(f, k) for f in done for k in first[f][0] if k[0] == "robust"])
    keys = {fk for fk, i in band.items() if i} | {(f, k) for f in done for k in first[f][0] if k[0] != "robust"}
    scores = energy(runs, done, only=keys)
    pairs = paired(runs, done, lambda f, k: (f, k) in keys)
    out = {"arenas": len(keys)}
    for name, _ in runs:
        deaths = Counter(rows[k]["class"] for f, k in keys for rows in data[name][f] if rows[k]["class"] != "lives")
        out[name] = deaths, scores.get((name, "both")), pairs.get(name)
    return out


def line(counter):
    return f"{sum(counter.values()):3d} (" + ", ".join(f"{c} {counter[c]}" for c in CLASSES) + ")"


def draw(runs, done, counts, png, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"asleep": "tab:purple", "out of reach": "tab:red", "stuck": "tab:gray", "astray": "tab:orange"}
    others = [name for name, _ in runs[1:]]
    panels = len(WORLDS) + bool(others)
    fig, axes = plt.subplots(1, panels, figsize=(3 + 1.6 * len(runs) * len(WORLDS) + 1.4 * len(others), 4.4),
                             gridspec_kw={"width_ratios": [len(runs)] * len(WORLDS) + [len(others) + 1] * bool(others)})
    for ax in axes[1:len(WORLDS)]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)
    top = max([sum(counts[name, world].values()) for name, _ in runs for world in WORLDS] + [1])
    axes[0].set_ylim(0, top * 1.35)  # room above the bars for the legend, clear of their counts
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
    axes[0].legend(fontsize=8, loc="upper right")
    if others:
        ax = axes[-1]
        diff = [scores[name, "both"][1] for name in others]
        error = [2 * scores[name, "both"][2] for name in others]
        ax.bar(range(len(others)), diff, yerr=error, capsize=4, color="tab:blue")
        ax.axhline(0, color="black", linewidth=0.8)
        tops = [max(d + e, 0) for d, e in zip(diff, error)]  # the error bar's top, or the zero line
        for i, (d, e, t) in enumerate(zip(diff, error, tops)):
            ax.text(i, t, f"{d:+.3f}\n± {e / 2:.3f}", ha="center", va="bottom", fontsize=8)
        low = min([d - e for d, e in zip(diff, error)] + [0])
        span = (max(tops) - low) or 1
        ax.set_ylim(low - 0.05 * span, max(tops) + 0.3 * span)  # room above the bars for their numbers
        ax.set_xticks(range(len(others)), others, fontsize=8)
        ax.set_title(f"energy against {runs[0][0]}, both worlds", fontsize=10)
        ax.set_ylabel("paired by arena; bars: twice the error")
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
        for i, (name, p) in enumerate(runs):
            several = len(members(p))
            print(f"  {name:<{width}} dies {line(counts[name, world])}"
                  + (f" over {several} runs" if several > 1 else "")
                  + (f"; where {runs[0][0]} lives {line(against[name, world][0])}; lives where {runs[0][0]} dies "
                     f"{line(against[name, world][1])}" if i and against[name, world] else ""))
    tables = {world: paired(runs, done, lambda f, k, world=world: k[0] == world) for world in WORLDS}
    tables["both"] = paired(runs, done)
    if any(tables["both"].values()):
        print(f"deaths paired by arena with {runs[0][0]} (where it dies and {runs[0][0]} lives, less where it lives "
              f"and {runs[0][0]} dies, ± the square root of their sum):")
        for name, _ in runs[1:]:
            if tables["both"][name]:
                print(f"  {name:<{width}} " + "; ".join(f"{world} {net(*tables[world][name])}"
                                                       for world in WORLDS + ("both",)))
    severed = cut(runs, done)
    if any(severed[name] for name, _ in runs):
        print("cut off (issue 58: no frontier over the floor held free, one over floor not held free):")
        for name, _ in runs:
            if severed[name]:
                print(f"  {name:<{width}} " + "; ".join(f"{world} {line(severed[name, world])}" for world in WORLDS))
            if (name, WORLDS[0], "sealed") in severed:
                print(f"  {'':<{width}} sealed (under {SEALED:.0%} of the floor seen): "
                      + "; ".join(f"{world} {line(severed[name, world, 'sealed'])}" for world in WORLDS))
    banded = bands(runs, done)
    print("robust, by the arena's forward gain (1 is the real robot on the parquet; arenas in brackets):")
    for name, _ in runs:
        print(f"  {name:<{width}} " + "; ".join(f"{band_name(i)} ({banded['arenas'][i]}) {line(banded[name, i]).strip()}"
                                               for i in range(len(BANDS))))
    fast = not_slow(runs, done)
    print(f"not slow (robust at {BANDS[1]:g} and above, and nominal; {fast['arenas']} arenas):")
    for i, (name, _) in enumerate(runs):
        deaths, score, pair = fast[name]
        text = f"  {name:<{width}} dies {line(deaths)}"
        if pair:
            text += f", {net(*pair)} paired with {runs[0][0]}"
        if score:
            text += f", energy {score[0]:.3f}"
            if i:
                text += f", {score[1]:+.3f} ± {score[2]:.3f} paired with {runs[0][0]}"
        print(text)
    scores = energy(runs, done)
    for world in WORLDS + ("both",):
        print(f"energy, {world}:")
        for i, (name, _) in enumerate(runs):
            mean, diff, error = scores[name, world]
            print(f"  {name:<{width}} {mean:.3f}" + (f", {diff:+.3f} ± {error:.3f} paired with {runs[0][0]}" if i else ""))
    kept = energy(runs, done, kept=True)
    if kept:
        print("energy with the chargers' store kept (issue 54), both worlds:")
        for i, (name, _) in enumerate(runs):
            mean, diff, error = kept[name, "both"]
            print(f"  {name:<{width}} {mean:.3f}" + (f", {diff:+.3f} ± {error:.3f} paired with {runs[0][0]}" if i else ""))
    lives = both_live(runs, done)
    if any(lives.values()):
        print(f"where both live, against {runs[0][0]} (both worlds):")
    for name, got in lives.items():
        if got:
            n, of, held, columns = got
            print(f"  {name:<{width}} {n} of {of} arenas, holding {held:+.3f} of its energy difference"
                  + "".join(f"; {c} {mean:+.4g} ± {error:.2g}" for c, (mean, error) in columns.items()))
    if args.png:
        draw(runs, done, counts, args.png, scores)


if __name__ == "__main__":
    main()
