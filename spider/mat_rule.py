"""
The judge's mats (spider/flat.py's SPIDER_MAT_COVER, task-and-progress.md) checked in each flat: how many, that every
arena's mats keep the rule (where the robot can lie, 1.5 m apart, out of each other's sight where they can be, every
floor the robot reaches within 8 m of way of one, every mat reachable past the chairs), and the way from the start to
the nearest mat; with --png, a picture of each flat: the first arena's way to the nearest mat over its floor, its
mats (yellow), chairs and start (blue), and the mats of all the arenas (small dots).

    python -m spider.mat_rule worlds/flat.json worlds/train worlds/test --arenas 64 [--png DIR]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

JUDGE = dict(SPIDER_MATS="1", SPIDER_CHAIRS="4", SPIDER_MAT_COVER="8")
AREA, FOODS, COVER = 20.0, 2, 8.0


def check(path, seeds, png=None):
    from spider import flat, forage2d

    f = flat.load(path)
    count = flat.chargers(f, FOODS, AREA)
    cells, _, graph = flat.floor_graph(f)
    worst, starts, notes, rows = 0.0, [], 0, []
    for seed in seeds:
        (_, centres, radii), mats, normals, start = flat.arena(f, seed, count, apart=forage2d.in_sight)
        mats = mats + start
        centres = centres + start
        assert len(mats) == count
        assert (flat.clearance(mats, centres, radii) > flat.MAT_CLEAR).all(), (path, seed)
        assert (np.linalg.norm(mats[:, None] - mats[None], axis=2) + 9 * np.eye(count)).min() >= 1.5, (path, seed)
        notes += bool(forage2d.in_sight(mats, normals))
        at = [int(np.linalg.norm(cells - m, axis=1).argmin()) for m in mats]
        ways = flat.mat_ways(graph, at)
        worst = max(worst, ways.max())
        assert ways.max() <= COVER, (path, seed, ways.max())
        low, _, seen = flat.reachable(f, centres, radii, start)
        index = np.floor((mats - low) / flat.CHECK).astype(int)
        assert seen[index[:, 0], index[:, 1]].all(), (path, seed)
        starts.append(ways[np.linalg.norm(cells - start, axis=1).argmin()])
        rows.append((mats, centres[len(flat.posts(f, flat.closed_doors())[0]):], start, ways))
    rooms = sum(r["area"] for r in f["rooms"] if not r["name"].startswith("balcony"))
    s = np.array(starts)
    print(f"{path:22} {rooms:6.1f} m2 {count:2} mats  {len(seeds)} arenas keep the rule, floor at most {worst:4.1f} m "
          f"of way from a mat; start to the nearest mat: median {np.median(s):4.1f} m, 90 % {np.quantile(s, 0.9):4.1f}"
          f" m, most {s.max():4.1f} m; mats in each other's sight in {notes} arenas", flush=True)
    if png:
        draw(f, cells, rows, png)
    return count, s


def draw(f, cells, rows, png):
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
    mats, legs, start, ways = rows[0]
    half = flat.CHECK / 2
    for (x, y), w in zip(cells, ways):
        t = min(w / COVER, 1.0)
        a, b = at(x - half, y + half), at(x + half, y - half)
        pen.rectangle([a, b], fill=(int(255 * t), int(200 * (1 - t)), 60, 90))
    image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
    pen = ImageDraw.Draw(image)
    for m, _, _, _ in rows:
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

    seeds = list(range(args.first, args.first + args.arenas))
    starts = []
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for path in flat.files(",".join(args.flats)):
        png = None
        if args.png:
            p = Path(path)
            name = "home" if p.name == "flat.json" else f"{p.parent.name}-{p.stem}"
            png = str(Path(args.png) / f"mats-{name}.png")
        starts.append(check(path, seeds, png)[1])
    s = np.concatenate(starts)
    print(f"all: start to the nearest mat median {np.median(s):.1f} m, 90 % {np.quantile(s, 0.9):.1f} m, most "
          f"{s.max():.1f} m", file=sys.stderr)


if __name__ == "__main__":
    main()
