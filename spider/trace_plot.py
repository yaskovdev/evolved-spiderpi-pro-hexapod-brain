"""Figures of decision traces (`planner2d film ... --trace T.csv`, one row a decision):

    python -m spider.trace_plot panels OUT.png A.csv B.csv ...   battery, offspring and each plate's stock over time,
                                                                 two panels a row, and a summary of each trace printed
    python -m spider.trace_plot map OUT.png FLATS SEED A.csv ... the traces' tracks on the flat's map, with the plates
                                                                 (numbered as in the trace), the start and the
                                                                 frontier places they went for awake (crosses)
    python -m spider.trace_plot aims FLATS SEED A.csv ...        what each trace's decisions awake went for, its
                                                                 frontier decisions in 20-minute spells, those for
                                                                 places outside the flat, and how far outside

A panel's title and the summary say where the time and the energy went: meals, the battery and offspring at the end,
what the plates wasted while full (and after the robot first charged at each) and what they hold at the end. map takes
the arena the traces were filmed in as film did (SPIDER_FLAT and the seed; --apart as the film's, as many plates as the
trace has, --charger-area's too) and warns if their meals are not at its plates, and prints how many of a trace's
decisions awake went for a frontier place outside the flat or in a wall or fixture (with a trace's aims, film --trace
since issue 55). aims takes the arena as map does: a frontier place outside the flat lies on the wall's line when it
is within a wall's thickness of the outline (the free frontier's, exp137), or in the outside the explorer walks to
through gaps in the walls (exp136). All need matplotlib."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def load(path):
    """A trace as arrays: t, battery, offspring, asleep, charging, meals, stock (decisions x plates), dark, x, y and,
    if it has them, aim (what the way went for: plate, dark, frontier, none) and aim_xy (decisions x 2; NaN: none)."""
    rows = list(csv.DictReader(open(path)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    plates = sorted((k for k in rows[0] if k.startswith("stock")), key=lambda k: int(k[5:]))
    stock = np.stack([col(k) for k in plates], 1) if plates else np.zeros((len(rows), 0))
    dark = np.array([[c == "1" for c in r["dark"]] for r in rows])
    d = dict(t=col("t"), battery=col("battery"), offspring=col("offspring"), asleep=col("asleep") > 0,
             charging=col("charging") > 0, meals=col("meals"), stock=stock, dark=dark, x=col("x"), y=col("y"))
    if "aim" in rows[0]:
        d["aim"] = np.array([r["aim"] for r in rows])
        d["aim_xy"] = np.array([[float(r["aim_x"] or "nan"), float(r["aim_y"] or "nan")] for r in rows])
    return d


def summary(d, reserve):
    """Where a trace's time and energy went. Each plate refills at its own constant rate (forage2d: reserve /
    U(refill)): its slope over its longest stretch neither eaten from nor full (the trace's 4 decimals are too coarse
    for one second's step); a full plate wastes that rate every second (waste; after: only after the robot first
    charged there). Without stocks (a film without reserve) the plates' figures are empty."""
    t, stock = d["t"], d["stock"]
    diff = np.diff(stock, axis=0, prepend=stock[:1])
    fill = np.full(stock.shape[1], np.nan)
    for p in range(stock.shape[1]):
        ok = (diff[:, p] >= 0) & (stock[:, p] < reserve - 1e-4)
        ok[0] = False
        best, start = (0, 0, 0), None
        for k, good in enumerate(np.append(ok, False)):
            if good and start is None:
                start = k - 1
            elif not good and start is not None:
                best = max(best, (k - 1 - start, start, k - 1))
                start = None
        if best[0] >= 60:
            fill[p] = (stock[best[2], p] - stock[best[1], p]) / (t[best[2]] - t[best[1]])
    full = stock >= reserve - 1e-6
    at = d["charging"][:, None] & (diff < 0)
    if stock.shape[1]:
        at &= diff == diff.min(axis=1, keepdims=True)
    first = np.array([t[np.argmax(a)] if a.any() else np.inf for a in at.T])
    waste = np.nan_to_num(fill) * full.sum(axis=0)
    after = np.array([np.nan_to_num(f) * (full[:, p] & (t > first[p])).sum() for p, f in enumerate(fill)])
    charging = d["charging"].sum()
    return dict(lived=t[-1], meals=int(d["meals"].sum()), end=d["battery"][-1], offspring=d["offspring"][-1],
                awake=(~d["asleep"]).sum(), charging=charging, lying=d["asleep"].sum() - charging, used=at.any(axis=0),
                first=first, fill=fill, waste=waste, after=after, left=stock[-1].sum())


def panels(out, paths, reserve, seconds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (len(paths) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(16, 3.2 * rows), squeeze=False, sharex=True)
    for i, path in enumerate(paths):
        d, ax, name = load(path), axes[i // 2][i % 2], Path(path).stem
        t = d["t"] / 60
        colours = [f"C{p}" for p in range(d["stock"].shape[1])]
        for p, c in enumerate(colours):
            s = d["stock"][:, p] / reserve
            ax.plot(t, np.where(d["dark"][:, p], np.nan, s), color=c, lw=0.9, alpha=0.8, label=f"plate {p}")
            ax.plot(t, np.where(d["dark"][:, p], s, np.nan), color=c, lw=0.9, alpha=0.8, ls=":")
        ax.plot(t, d["battery"], color="k", lw=1.6, label="battery")
        ax.plot(t, d["battery"] + d["offspring"], color="darkgreen", lw=1.2, ls="--", label="battery + offspring")
        # Lying: a strip at the bottom, in the colour of the plate it charges at, grey while it does not charge.
        which = np.diff(d["stock"], axis=0, prepend=d["stock"][:1]).argmin(axis=1) if colours else None
        for k in np.nonzero(d["asleep"])[0]:
            colour = colours[which[k]] if d["charging"][k] and colours else "0.6"
            ax.axvspan(t[k] - 1 / 60, t[k], ymin=0, ymax=0.06, color=colour, lw=0)
        s = summary(d, reserve)
        died = "" if s["lived"] >= seconds - 1 else f"died at {s['lived'] / 60:.0f} min, "
        ax.set_title(f"{name}: {died}{s['meals']} meals, end {s['end']:.2f}, offspring {s['offspring']:.2f}; plates "
                     f"wasted {s['waste'].sum():.2f} ({s['after'].sum():.2f} after first meal), {s['left']:.2f} left",
                     fontsize=8)
        ax.set_ylim(-0.02, max(1.05, (d["battery"] + d["offspring"]).max() + 0.05))
        ax.set_xlim(0, seconds / 60)
        ax.grid(alpha=0.3)
        print(f"{name}: lived {s['lived']:.0f} s, meals {s['meals']}, end {s['end']:.3f}, offspring "
              f"{s['offspring']:.3f}, awake {s['awake']:.0f} s, charging {s['charging']:.0f} s, lying uncharged "
              f"{s['lying']:.0f} s")
        for p in range(len(s["fill"])):
            print(f"  plate {p}: fill {s['fill'][p] * 3600:.3f}/h, used {s['used'][p]}, first meal "
                  f"{s['first'][p] / 60:.0f} min, wasted {s['waste'][p]:.3f} ({s['after'][p]:.3f} after it)")
    for ax in axes.flat[len(paths):]:
        ax.set_visible(False)
    axes[0][0].legend(fontsize=7, loc="upper right", ncol=2)
    for k, ax in enumerate(axes.flat):
        if k >= len(paths) - 2:
            ax.set_xlabel("minutes")
            ax.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(out)


COLOURS = [(200, 30, 30), (20, 150, 40), (30, 90, 220), (160, 60, 200), (230, 130, 0), (0, 160, 170)]


def plates_of(paths, foods=None):
    """How many plates the films' arena has: foods, or as many as the first trace has stock columns (a film with
    --charger-area has more than its --foods in the larger flats: drawn with 4, flat 3's 6 plates lay elsewhere), or 4
    if it has none."""
    if foods is not None:
        return foods
    with open(paths[0]) as f:
        return sum(k.startswith("stock") for k in next(csv.reader(f))) or 4


def arena(flats, seed, foods, apart):
    """The film's flat, its plates (the flat's frame), the start, and the flip that puts a trace's places (the start's
    frame) onto the flat."""
    from spider import flat, forage2d

    names = flat.files(flats)
    k, mirrored = flat.chosen(seed, len(names))
    f = flat.load(names[k])
    _, tags, normals, start = flat.arena(f, seed, foods, apart=forage2d.in_sight if apart else None)
    # A mirrored arena (flat.worlds) is the flat mirrored about the start: the trace's places mirror back onto it.
    return f, tags + forage2d.DOCK * normals + start, start, np.array([-1.0 if mirrored else 1.0, 1.0])


def track_map(out, flats, seed, paths, foods, apart):
    from PIL import Image, ImageDraw

    from spider import flat

    f, plates, start, flip = arena(flats, seed, foods, apart)
    flat.draw(f, out, scale=100, closed=flat.closed_doors())
    image = Image.open(out)
    pen = ImageDraw.Draw(image)
    xs, ys = zip(*f["outline"])
    left, bottom, margin = min(xs), min(ys), 0.3
    height = max(ys) - bottom + 2 * margin
    at = lambda x, y: ((x - left + margin) * 100, (height - (y - bottom + margin)) * 100)
    for colour, path in zip(COLOURS, paths):
        d = load(path)
        places = start + flip * np.stack([d["x"], d["y"]], 1)
        pen.line([at(*q) for q in places], fill=colour, width=1)
        # Every meal is at a plate: one far from them all means another arena than the film's.
        meals = places[d["charging"] & ~np.append(False, d["charging"][:-1])]
        far = np.linalg.norm(meals[:, None] - plates[None], axis=2).min(axis=1, initial=np.inf) > 0.3
        if far.any():
            print(f"warning: {Path(path).stem} starts {far.sum()} of its {len(meals)} charges more than 0.3 m from "
                  f"every plate: not the film's flat, seed, foods or apart?", file=sys.stderr)
        if "aim" in d:
            frontier = (d["aim"] == "frontier") & ~d["asleep"]
            aims = start + flip * d["aim_xy"][frontier]
            spots = np.unique(np.round(aims, 2), axis=0)
            for q in spots:
                x, y = at(*q)
                pen.line((x - 4, y - 4, x + 4, y + 4), fill=colour, width=2)
                pen.line((x - 4, y + 4, x + 4, y - 4), fill=colour, width=2)
            outside, solid = places_in(f, aims)
            print(f"{Path(path).stem}: {frontier.sum()} decisions awake went for the frontier, at {len(spots)} "
                  f"places; {outside.sum()} of them outside the flat, {solid.sum()} in a wall or fixture")
    for k, q in enumerate(plates):
        x, y = at(*q)
        pen.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(0, 0, 0), width=3)
        pen.text((x + 11, y - 6), str(k), fill=(0, 0, 0))
    x, y = at(*start)
    pen.line((x - 8, y, x + 8, y), fill=(0, 0, 0), width=2)
    pen.line((x, y - 8, x, y + 8), fill=(0, 0, 0), width=2)
    # The legend, at the bottom right (outside the floor in the home flat), as wide as its longest name.
    wide = 48 + max(pen.textlength(Path(path).stem) for path in paths)
    for i, (colour, path) in enumerate(zip(COLOURS, paths)):
        x0, y0 = image.size[0] - wide, image.size[1] - 22 * (len(paths) - i) - 32
        pen.rectangle((x0 - 6, y0 - 4, image.size[0] - 4, y0 + 18), fill=(60, 60, 60))
        pen.line((x0, y0 + 7, x0 + 30, y0 + 7), fill=colour, width=4)
        pen.text((x0 + 38, y0), Path(path).stem, fill=(255, 255, 255))
    image.save(out)
    print(out, "start", np.round(start, 2).tolist(), "plates", np.round(plates, 2).tolist())


def places_in(f, points):
    """Which points (n x 2, the flat's frame) lie outside the flat's outline, and which in its walls or fixtures."""
    from matplotlib.path import Path as Polygon

    outside = ~Polygon(f["outline"]).contains_points(points)
    boxes = np.array(f["walls"] + [x["box"] for x in f["fixtures"] if "box" in x], float).reshape(-1, 4)
    p = points[:, None]
    solid = ((p[..., 0] >= boxes[:, 0]) & (p[..., 0] <= boxes[:, 2]) & (p[..., 1] >= boxes[:, 1])
             & (p[..., 1] <= boxes[:, 3])).any(axis=1) & ~outside
    return outside, solid


def beyond(f, points):
    """How far points (n x 2, the flat's frame) lie from the flat's outline."""
    a = np.array(f["outline"], float)
    ab = np.roll(a, -1, axis=0) - a
    t = np.clip(((points[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * ab), axis=-1).min(axis=1, initial=np.inf)


def aims(flats, seed, paths, foods, apart, spell=1200.0):
    f, _, start, flip = arena(flats, seed, foods, apart)
    for path in paths:
        d = load(path)
        if "aim" not in d:
            print(f"{Path(path).stem}: no aims (film --trace since issue 55)")
            continue
        awake = ~d["asleep"]
        frontier = (d["aim"] == "frontier") & awake
        places = start + flip * d["aim_xy"][frontier]
        outside, _ = places_in(f, places)
        far = beyond(f, places[outside])
        out = np.zeros(len(d["t"]), bool)
        out[np.nonzero(frontier)[0][outside]] = True
        spells = np.arange(0.0, d["t"].max() + spell, spell)
        per = lambda m: np.histogram(d["t"][m], spells)[0].tolist()
        print(f"{Path(path).stem}: {awake.sum()} decisions awake went for: "
              + ", ".join(f"{a} {((d['aim'] == a) & awake).sum()}" for a in ("plate", "dark", "frontier", "none")))
        print(f"  the frontier, a spell of {spell / 60:g} min each: {per(frontier)}; places outside the flat: "
              f"{per(out)}")
        if far.size:
            print(f"  {far.size} outside, beyond the outline by: median {np.median(far):.2f} m, 90 % "
                  f"{np.quantile(far, 0.9):.2f} m, max {far.max():.2f} m; beyond 0.5 m: {(far > 0.5).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("panels", help="battery, offspring and plates over time")
    p.add_argument("out")
    p.add_argument("traces", nargs="+")
    p.add_argument("--reserve", type=float, default=0.5, help="a full plate's stock (the film's --reserve)")
    p.add_argument("--seconds", type=float, default=7200, help="the film's length (its --seconds)")
    m = commands.add_parser("map", help="the tracks on the flat's map")
    m.add_argument("out")
    m.add_argument("flats", help="the film's SPIDER_FLAT (with several, the seed's flat, mirrored if it was)")
    m.add_argument("seed", type=int, help="the arena (film's seed)")
    m.add_argument("traces", nargs="+")
    m.add_argument("--foods", type=int, default=None,
                   help="how many plates the arena has (default: the first trace's stock columns, so a film's "
                        "--charger-area too; 4 if it has none)")
    m.add_argument("--apart", action=argparse.BooleanOptionalAction, default=True,
                   help="the film's apart (its brain's args.json; every brain since issue 35 has it)")
    a = commands.add_parser("aims", help="what the decisions awake went for, and the frontier places outside")
    a.add_argument("flats", help="as map's")
    a.add_argument("seed", type=int, help="as map's")
    a.add_argument("traces", nargs="+")
    a.add_argument("--foods", type=int, default=None, help="as map's")
    a.add_argument("--apart", action=argparse.BooleanOptionalAction, default=True, help="as map's")
    a.add_argument("--spell", type=float, default=1200.0, help="seconds a spell")
    args = parser.parse_args()
    if args.command == "panels":
        panels(args.out, args.traces, args.reserve, args.seconds)
    elif args.command == "map":
        track_map(args.out, args.flats, args.seed, args.traces, plates_of(args.traces, args.foods), args.apart)
    else:
        aims(args.flats, args.seed, args.traces, plates_of(args.traces, args.foods), args.apart, args.spell)


if __name__ == "__main__":
    main()
