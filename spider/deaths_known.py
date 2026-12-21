"""The plates a dying robot knew (experiment 167): for each run of spider.deaths and world, over the flats every run
has (with plates.tsv), its deaths by class and how many of them its memory knew every plate of the arena by
(plates.tsv's known_at no later than it lived), the arenas it lives in likewise; and the plates unknown at its deaths,
by whether its map held the floor before the plate's tag looked (floor_at no later: its frontier no longer led there)
or never. Each run is NAME=DIR with {f} in DIR for the flat; DIR may be several, comma-separated, taken as one (as
spider.deaths_compare's). --png draws them, a row a world:

    python -m spider.deaths_known B50L05=runs/exp166d/X0U3WF8DKCRMIFOD5KG35B50L05-{f}-k0 \\
        --flats home 1 3 4 5 8 --png images/exp167-known.png

It prints too each run's deaths asleep away from a plate (lain down farther than AWAY from it, experiment 166) and by
one, with how many of them had no frontier left (deaths.tsv's frontier inf, where the run has that column); those by
one with a frontier left by what was lit at the robot's last wake: every lit plate unknown to it then (and how many
plates it knew by its death), a plate it knew lit, or none lit (experiment 170); and, for the first run against each
other of one DIR, in the arenas where one dies and the other lives, the plates each knew by the dying one's death
(experiment 167).
"""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict

from spider.deaths import CLASSES
from spider.deaths_compare import WORLDS, gather, members

AWAY = 0.3  # m from the nearest plate past which a robot lain down is not on it (deaths.tsv's slept_plate)


def none_left(row):
    """Whether no frontier was left at the death (deaths.tsv's frontier inf); None if the run has no such column."""
    frontier = row.get("frontier")
    return None if frontier in (None, "") else math.isinf(float(frontier))


def plates(path):
    """plates.tsv's rows by (world, seed)."""
    out = defaultdict(list)
    with open(os.path.join(path, "plates.tsv")) as f:
        for p in csv.DictReader(f, delimiter="\t"):
            out[p["world"], p["seed"]].append(p)
    return out


def known(runs, flats):
    """runs: [(name, DIR with {f})]. Returns the flats every DIR of every run has plates.tsv in and, for each run and
    world, its arenas by class ("lives" too) whose memory knew every plate by their end, those whose memory missed
    some, and the plates unknown at its deaths whose floor its map held before their tags and those it never held."""
    flats = [f for f in flats if all(os.path.exists(os.path.join(d.format(f=f), "plates.tsv"))
                                     for _, p in runs for d in members(p))]
    done, data = gather(runs, flats)
    out = {}
    for name, p in runs:
        tables = {f: [plates(d.format(f=f)) for d in members(p)] for f in done}
        for world in WORLDS:
            knew, missed, held, never = Counter(), Counter(), 0, 0
            for f in done:
                for rows, table in zip(data[name][f], tables[f]):
                    for key, r in rows.items():
                        if key[0] != world:
                            continue
                        lived = float(r["lived"])
                        unknown = [q for q in table[key] if float(q["known_at"]) > lived]
                        (missed if unknown else knew)[r["class"]] += 1
                        if r["class"] != "lives":
                            held += sum(float(q["floor_at"]) <= lived for q in unknown)
                            never += sum(float(q["floor_at"]) > lived for q in unknown)
            out[name, world] = knew, missed, held, never
    return done, out


def asleep(runs, done, data):
    """Each run's deaths asleep in each world: [away from a plate, those with no frontier left, by one, those with no
    frontier left], the frontier counts None if a DIR has no frontier column."""
    out = {}
    for name, _ in runs:
        for world in WORLDS:
            counts, column = [0, 0, 0, 0], True
            for f in done:
                for rows in data[name][f]:
                    for key, r in rows.items():
                        if key[0] != world or r["class"] != "asleep":
                            continue
                        i = 0 if float(r["slept_plate"] or "nan") > AWAY else 2
                        left = none_left(r)
                        counts[i] += 1
                        counts[i + 1] += bool(left)
                        column = column and left is not None
            out[name, world] = counts if column else [counts[0], None, counts[2], None]
    return out


def lit_at_wake(runs, done, data):
    """Each run's deaths asleep by a plate with a frontier left in each world, by what was lit at its last wake
    (deaths.tsv's wake and lit): [every plate lit then unknown to its memory, a plate it knew lit, none lit, and of the
    first the plates it knew by its death, a Counter]; None if a DIR has no wake, lit or frontier column."""
    out = {}
    for name, p in runs:
        tables = {f: [plates(d.format(f=f)) for d in members(p)] for f in done}
        for world in WORLDS:
            counts, column = [0, 0, 0, Counter()], True
            for f in done:
                for rows, table in zip(data[name][f], tables[f]):
                    for key, r in rows.items():
                        if key[0] != world or r["class"] != "asleep" or float(r["slept_plate"] or "nan") > AWAY:
                            continue
                        left = none_left(r)
                        if left is None or not r.get("wake") or not r.get("lit"):
                            column = False
                            continue
                        if left:
                            continue
                        wake, lived, lit = float(r["wake"]), float(r["lived"]), set(r["lit"].split(","))
                        shown = [float(q["known_at"]) <= wake for q in table[key] if q["plate"] in lit]
                        i = 2 if not shown else 1 if any(shown) else 0
                        counts[i] += 1
                        if i == 0:
                            counts[3][sum(float(q["known_at"]) <= lived for q in table[key])] += 1
            out[name, world] = counts if column else None
    return out


def by_other(runs, done, data):
    """The first run against each other run of one DIR, both ways, in each world: [the arenas where the first named
    dies and the second lives, the plates the dying one knew by its death and the living one by then (summed over
    the arenas), the arenas where the living one knew more, fewer, and with no frontier left at the death (None if
    the dying run has no frontier column)], by (dying, living, world)."""
    single = [name for name, p in runs if len(members(p)) == 1]
    if not single or single[0] != runs[0][0]:
        return {}
    tables = {(name, f): plates(p.format(f=f)) for name, p in runs if name in single for f in done}
    out = {}
    for other in single[1:]:
        for dies, lives in ((single[0], other), (other, single[0])):
            for world in WORLDS:
                t = [0, 0, 0, 0, 0, 0]
                for f in done:
                    living = data[lives][f][0]
                    for key, r in data[dies][f][0].items():
                        if key[0] != world or r["class"] == "lives" or living[key]["class"] != "lives":
                            continue
                        lived = float(r["lived"])
                        nx = sum(float(q["known_at"]) <= lived for q in tables[dies, f][key])
                        ny = sum(float(q["known_at"]) <= lived for q in tables[lives, f][key])
                        left = none_left(r)
                        t = [t[0] + 1, t[1] + nx, t[2] + ny, t[3] + (ny > nx), t[4] + (ny < nx),
                             None if left is None or t[5] is None else t[5] + left]
                out[dies, lives, world] = t
    return out


def draw(runs, done, out, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"asleep": "tab:purple", "out of reach": "tab:red", "stuck": "tab:gray", "astray": "tab:orange"}
    fig, axes = plt.subplots(len(WORLDS), 2, figsize=(4 + 2.6 * len(runs), 3.6 * len(WORLDS)),
                             gridspec_kw={"width_ratios": [3, 1.2]}, squeeze=False)
    for j, world in enumerate(WORLDS):
        ax, xs, labels, top = axes[j, 0], [], [], 1
        for i, (name, _) in enumerate(runs):
            for q, (part, hatch, label) in enumerate(zip(out[name, world][:2], ("", "//"),
                                                         ("knew every plate", "missed some"))):
                x, bottom = i * 2.6 + q, 0
                for c in CLASSES:
                    ax.bar(x, part[c], bottom=bottom, color=colours[c], hatch=hatch, edgecolor="white",
                           label=c if (i, q) == (0, 0) else None)
                    bottom += part[c]
                ax.text(x, bottom, f"{bottom}\n(lives {part['lives']})", ha="center", va="bottom", fontsize=7)
                top = max(top, bottom)
                xs.append(x)
                labels.append(f"{name}\n{label}")
        ax.set_xticks(xs, labels, fontsize=7)
        ax.set_title(f"{world}, flats {', '.join(done)}: deaths by the plates known", fontsize=9)
        ax.set_ylabel("deaths")
        ax.set_ylim(0, top * 1.3)
        if j == 0:
            ax.legend(fontsize=7)
        ax = axes[j, 1]
        top = max(sum(out[name, world][2:]) for name, _ in runs) or 1
        for i, (name, _) in enumerate(runs):
            held, never = out[name, world][2:]
            ax.bar(i, never, color="tab:blue", label="floor never held" if i == 0 else None)
            ax.bar(i, held, bottom=never, color="tab:cyan", label="floor held, tag unseen" if i == 0 else None)
            ax.text(i, held + never, str(held + never), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(runs)), [name for name, _ in runs], fontsize=7)
        ax.set_title(f"{world}: plates unknown at the deaths", fontsize=9)
        ax.set_ylim(0, top * 1.3)
        if j == 0:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="NAME=DIR, {f} in DIR for the flat")
    parser.add_argument("--flats", nargs="+", default=["1", "3", "4", "5"])
    parser.add_argument("--png", help="draw them here")
    args = parser.parse_args()
    runs = [tuple(r.split("=", 1)) for r in args.runs]
    done, out = known(runs, args.flats)
    print(f"flats every run has plates.tsv in: {', '.join(done) or 'none'}")
    if not done:
        return
    width = max(len(name) for name, _ in runs)
    for world in WORLDS:
        print(f"{world} (in brackets: knowing every plate):")
        for name, _ in runs:
            knew, missed, held, never = out[name, world]
            print(f"  {name:<{width}} dies {sum(knew[c] + missed[c] for c in CLASSES)} "
                  f"({sum(knew[c] for c in CLASSES)}): "
                  + ", ".join(f"{c} {knew[c] + missed[c]} ({knew[c]})" for c in CLASSES)
                  + f"; lives {knew['lives'] + missed['lives']} ({knew['lives']}); plates unknown at the deaths: "
                    f"floor held {held}, never {never}")
    _, data = gather(runs, done)
    sleeps = asleep(runs, done, data)
    print(f"deaths asleep away from a plate (farther than {AWAY} m) and by one (in brackets: with no frontier left):")
    for world in WORLDS:
        for name, _ in runs:
            away, away_left, by, by_left = ("?" if n is None else n for n in sleeps[name, world])
            print(f"  {world:<7} {name:<{width}} away {away} ({away_left}), by one {by} ({by_left})")
    wakes = lit_at_wake(runs, done, data)
    print("deaths asleep by a plate with a frontier left, by what was lit at the last wake:")
    for world in WORLDS:
        for name, _ in runs:
            if wakes[name, world] is None:
                print(f"  {world:<7} {name:<{width}} ? (no wake, lit or frontier column)")
                continue
            unknown, lit, none, knew = wakes[name, world]
            print(f"  {world:<7} {name:<{width}} {unknown + lit + none}: every lit plate unknown {unknown}"
                  + (" (it knew " + ", ".join(f"{k} plates in {n}" for k, n in sorted(knew.items())) + ")"
                     if knew else "") + f", a plate it knew lit {lit}, none lit {none}")
    others = by_other(runs, done, data)
    if others:
        print("where one dies and the other lives, the plates each knew by the death:")
    for (dies, lives, world), (n, nx, ny, more, fewer, left) in others.items():
        if n:
            print(f"  {world:<7} {dies} dies and {lives} lives in {n}: {dies} knew {nx / n:.2f}, {lives} {ny / n:.2f}; "
                  f"{lives} more in {more}, fewer in {fewer}"
                  + ("" if left is None else f"; no frontier left in {left}"))
    if args.png:
        draw(runs, done, out, args.png)


if __name__ == "__main__":
    main()
