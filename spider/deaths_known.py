"""The plates a dying robot knew (experiment 167): for each run of spider.deaths and world, over the flats every run
has (with plates.tsv), its deaths by class and how many of them its memory knew every plate of the arena by
(plates.tsv's known_at no later than it lived), the arenas it lives in likewise; and the plates unknown at its deaths,
by whether its map held the floor before the plate's tag looked (floor_at no later: its frontier no longer led there)
or never. Each run is NAME=DIR with {f} in DIR for the flat; DIR may be several, comma-separated, taken as one (as
spider.deaths_compare's). --png draws them, a row a world:

    python -m spider.deaths_known B50L05=runs/exp166d/X0U3WF8DKCRMIFOD5KG35B50L05-{f}-k0 \\
        --flats home 1 3 4 5 8 --png images/exp167-known.png
"""
import argparse
import csv
import os
from collections import Counter, defaultdict

from spider.deaths import CLASSES
from spider.deaths_compare import WORLDS, gather, members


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
    if args.png:
        draw(runs, done, out, args.png)


if __name__ == "__main__":
    main()
