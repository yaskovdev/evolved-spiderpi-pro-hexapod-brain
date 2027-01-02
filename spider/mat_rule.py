"""
The judge's mats (spider/flat.py's SPIDER_MAT_COVER, task-and-progress.md) checked in each flat: how many, that every
arena's mats keep the rule (where the robot can lie, 1.5 m apart, out of each other's sight, every floor the robot
can get to from the start past the chairs within 8 m of way of one at omni5's width), and the way from the start to
the nearest mat and between the two nearest mats (the worst arena's); the stock's steady-state balance (balance, the
owner's addendum, item 20); with --png, a picture of each flat: the first arena's way to the nearest mat over its floor, its
mats (yellow), chairs and start (blue), and the mats of all the arenas (small dots).

    python -m spider.mat_rule worlds/flat.json worlds/train worlds/test --arenas 64 [--png DIR]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

JUDGE = dict(SPIDER_MATS="1", SPIDER_CHAIRS="4", SPIDER_MAT_COVER="8", SPIDER_BATTERY="0.07,0.35,0.20,0.11")
AREA, FOODS, COVER = 20.0, 2, 8.0
# The judge's battery and stock (pc/teacher_flags.sh's SCORE and AGENTS.md's The judge).
LIFE, RESERVE, REFILL = 2388.0, 0.218, 6790.0


def balance():
    """The stock's steady state (batteries a second): a mat gives back at most its refill on average, whatever the
    brain does (a full mat wastes it, a dark one keeps it). Lying on one mat for ever loses the lying drain less the
    refill: from a full battery and a full mat, dead within (1 + RESERVE) over that; so one mat never keeps a robot
    alive for a week. Two mats, lain on in turn: each left empty and back to it when it is full again (away REFILL s,
    so none of its refill wasted), lying a = REFILL - 2 w on each and walking w each way, gain 2 refill (2 a + 2 w) and
    spend 2 a lying + 2 w walking: it pays while w <= REFILL (2 refill - lying) / (2 refill - 2 lying + walking), way m
    at omni5's forward speed."""
    from spider import forage2d, world2d

    lying, walking = forage2d.LYING_DRAIN / LIFE, forage2d.walking_drain(LIFE)
    refill = RESERVE / REFILL
    one = lying - refill
    walk = REFILL * (2 * refill - lying) / (2 * refill - 2 * lying + walking)
    return dict(lying=lying, walking=walking, refill=refill, share=refill / lying, one_loss=one,
                one_life=(1 + RESERVE) / one, two_gain=2 * refill - lying, walk=walk, way=walk * world2d.FORWARD)


def check(path, seeds, png=None):
    from spider import flat

    f = flat.load(path)
    count = flat.chargers(f, FOODS, AREA)
    screen = flat.screens(f)
    bare = len(flat.posts(f, flat.closed_doors())[0])
    worst, starts, rows, pairs = 0.0, [], [], []
    for seed in seeds:
        (_, centres, radii), mats, normals, start = flat.arena(f, seed, count)
        mats = mats + start
        centres = centres + start
        assert len(mats) == count
        assert (flat.clearance(mats, centres, radii) > flat.MAT_CLEAR).all(), (path, seed)
        assert (np.linalg.norm(mats[:, None] - mats[None], axis=2) + 9 * np.eye(count)).min() >= 1.5, (path, seed)
        assert all(flat.hidden(m, np.delete(mats, k, 0), screen).all() for k, m in enumerate(mats)), (path, seed)
        cells, _, graph = flat.floor_graph(f, None, (centres[bare:], radii[bare:]), start)
        at = [int(np.linalg.norm(cells - m, axis=1).argmin()) for m in mats]
        assert np.linalg.norm(cells[at] - mats, axis=1).max() < 1e-6, (path, seed)
        ways = flat.mat_ways(graph, at)
        from scipy.sparse.csgraph import dijkstra
        apart = dijkstra(graph, directed=False, indices=np.asarray(at))[:, at] + np.diag(np.full(count, np.inf))
        pairs.append(apart.min())
        worst = max(worst, ways.max())
        assert ways.max() <= COVER, (path, seed, ways.max())
        starts.append(ways[np.linalg.norm(cells - start, axis=1).argmin()])
        rows.append((mats, centres[bare:], start, ways, cells))
    rooms = sum(r["area"] for r in f["rooms"] if not r["name"].startswith("balcony"))
    s = np.array(starts)
    print(f"{path:22} {rooms:6.1f} m2 {count:2} mats  {len(seeds)} arenas keep the rule, floor at most {worst:4.1f} m "
          f"of way from a mat; start to the nearest mat: median {np.median(s):4.1f} m, 90 % {np.quantile(s, 0.9):4.1f}"
          f" m, most {s.max():4.1f} m; the two nearest mats at most {max(pairs):4.1f} m of way apart", flush=True)
    if png:
        draw(f, rows, png)
    return count, s, max(pairs)


def draw(f, rows, png):
    from PIL import Image, ImageDraw

    from spider import flat

    scale = 100
    flat.draw(f, png, scale=scale, closed=flat.closed_doors())
    image = Image.open(png).convert("RGB")
    shade = Image.new("RGBA", image.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(shade)
    xs, ys = zip(*f["outline"])
    left, bottom, margin = min(xs), min(ys), 0.3
    height = max(ys) - bottom + 2 * margin
    at = lambda x, y: ((x - left + margin) * scale, (height - (y - bottom + margin)) * scale)
    mats, legs, start, ways, cells = rows[0]
    half = flat.CHECK / 2
    for (x, y), w in zip(cells, ways):
        t = min(w / COVER, 1.0)
        a, b = at(x - half, y + half), at(x + half, y - half)
        pen.rectangle([a, b], fill=(int(255 * t), int(200 * (1 - t)), 60, 90))
    image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
    pen = ImageDraw.Draw(image)
    for m, *_ in rows:
        for x, y in m:
            u, v = at(x, y)
            pen.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(200, 160, 0))
    for x, y in mats:
        u, v = at(x, y)
        r = 0.15 * scale
        pen.ellipse([u - r, v - r, u + r, v + r], fill=(255, 215, 0), outline=(0, 0, 0), width=2)
    for x, y in legs:
        u, v = at(x, y)
        pen.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(120, 60, 20))
    u, v = at(*start)
    pen.ellipse([u - 10, v - 10, u + 10, v + 10], fill=(30, 90, 220))
    image.save(png)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flats", nargs="+", help="flats' files or folders (flat.files)")
    parser.add_argument("--arenas", type=int, default=64)
    parser.add_argument("--first", type=int, default=2000100)
    parser.add_argument("--png", help="a picture of each flat into this folder")
    args = parser.parse_args()
    os.environ.update(JUDGE)
    from spider import flat

    b = balance()
    print(f"balance: lying {b['lying']:.3g}, walking {b['walking']:.3g}, a mat's refill {b['refill']:.3g} batteries a s"
          f" ({b['share']:.2f} of lying's); one mat loses {b['one_loss']:.3g} a s, dead within {b['one_life'] / 3600:.1f}"
          f" h from full; two gain {b['two_gain']:.3g} a s lying and pay a walk of up to {b['walk']:.0f} s a leg "
          f"({b['way']:.0f} m at full speed)", flush=True)
    seeds = list(range(args.first, args.first + args.arenas))
    starts, pairs = [], []
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for path in flat.files(",".join(args.flats)):
        png = None
        if args.png:
            p = Path(path)
            name = "home" if p.name == "flat.json" else f"{p.parent.name}-{p.stem}"
            png = str(Path(args.png) / f"mats-{name}.png")
        _, s, pair = check(path, seeds, png)
        starts.append(s)
        pairs.append(pair)
    s = np.concatenate(starts)
    print(f"all: start to the nearest mat median {np.median(s):.1f} m, 90 % {np.quantile(s, 0.9):.1f} m, most "
          f"{s.max():.1f} m; the two nearest mats at most {max(pairs):.1f} m of way apart", file=sys.stderr)


if __name__ == "__main__":
    main()
