"""One arena of a reflex brain (or its teacher, --teach) or an oracle, recorded: a timeline every 30 s (where it is,
its battery, asleep or not, the touching, the chargers' dark times), its map's occupied cells by how far they are from
the nearest true surface (stray ones can close a doorway, issue 48), and a PNG of the map (the reflex brain's, or
oracle-sonar-map's) over the true walls and posts with its way, its touches (black dots), the plates (orange: lit at
the end, grey: dark) and where it ended (a cross); for a reflex brain also what it sensed at its last decision: the
plate its memory held lit, the frontier it went for, its way's target (a blue square) and the way's first steps (a
green line; issue 55), and, in a single flat (SPIDER_FLAT one file), where the frontier it went for lay while it was
awake: outside the flat (and how far past its outline), in a fixture, a wall or a closed door, or on the floor, and
how many of the map's free cells, unknown cells looked at and frontier cells lie past the outline (the camera reading
a wall too far, forage2d.MEASURED_PLACE, maps floor behind it). With --targets the PNG also marks each frontier cell
it went for while awake. Its other arguments are planner2d film's, the PNG for the GIF:

    SPIDER_FLAT=worlds/train/4.json python -m spider.map_diag runs/exp93-memory/champion.npz 2000003 x.png --teach
        --nominal --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ...

Alone an arena draws other noise than in score's batch (one generator a batch): with score's --episodes (and --first)
it runs that batch and shows the arena as score ran it.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from spider import fast_reflex, forage2d, planner2d

seen = {}


class Spy:
    """An agent as it is, keeping the world's truth from its first observation (where the plates are)."""

    def __init__(self, agent):
        object.__setattr__(self, "agent", agent)

    def __call__(self, o):
        if "truth" not in seen:
            seen["truth"] = o["truth"]
            seen["centres"], seen["radii"] = np.array(o["truth"]["centres"]), np.array(o["truth"]["radii"])
        command = self.agent(o)
        k = seen.get("k")
        if k is not None and hasattr(self.agent, "goal") and np.ravel(o["alive"])[k]:
            awake = "asleep" not in o or not np.ravel(o["asleep"])[k]
            x, y = self.agent.goal[k]
            seen.setdefault("goals", []).append((float(o["time"]), awake, x, y, held(self.agent, k, x, y)))
        return command

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def __setattr__(self, name, value):
        setattr(self.agent, name, value)


def spied(make):
    def made(*args, **kwargs):
        seen["agent"] = make(*args, **kwargs)
        return Spy(seen["agent"])

    return made


def held(agent, k, x, y):
    """What the reflex brain k's map holds at (x, y) (NaN with no such point or map): below 0 free, 0 unknown, above
    0 an obstacle may be there."""
    brain = agent if hasattr(agent, "grid") else getattr(agent, "brain", None)
    if brain is None or np.isnan(x):
        return np.nan
    i, j = int((x + fast_reflex.EXTENT) // fast_reflex.CELL), int((y + fast_reflex.EXTENT) // fast_reflex.CELL)
    return float(np.asarray(brain.grid[k]).reshape(-1)[i * fast_reflex.GRID + j])


def by_held(rows):
    """The seconds of (what the map held, seconds) rows by what it held: free, unknown, may hold an obstacle."""
    rows = np.asarray(rows, float).reshape(-1, 2)
    return {"free": rows[rows[:, 0] < 0, 1].sum(), "unknown": rows[rows[:, 0] == 0, 1].sum(),
            "may hold an obstacle": rows[rows[:, 0] > 0, 1].sum()}


def decision(brain, k):
    """What the reflex brain k sensed at its last decision (its sensed inputs): where it was and its heading, the
    nearest plate its memory held lit (or None), the frontier it went for (or None), and its way's target (that
    plate, else that frontier, else None) with the world direction (rad) of the way's first steps."""
    x, (px, py), hd = brain.sensed[k], brain.last_pos[k], float(brain.last_heading[k])
    at = lambda d, a: (px + d * np.cos(hd + a), py + d * np.sin(hd + a))
    plate = at(4 * x[9], np.arctan2(x[10], x[11])) if x[8] > 0 else None
    block = tuple(brain.goal[k]) if brain.frontier and not np.isnan(brain.goal[k, 0]) else None
    target, way = plate if plate is not None else block, None
    if brain.path and target is not None:
        p = 17 + 4 * brain.frontier
        way = hd + np.arctan2(x[p], x[p + 1])
    return {"at": (px, py), "heading": hd, "plate": plate, "block": block, "target": target, "way": way}


def single_flat(centres):
    """The single flat (SPIDER_FLAT one file) and where the arena's start lies in it, or None in several flats (each
    arena mirrored or not)."""
    from spider import flat
    names = flat.files(os.environ.get("SPIDER_FLAT", "")) if os.environ.get("SPIDER_FLAT") else []
    if len(names) != 1:
        return None
    f = flat.load(names[0])
    # The arena's posts are the flat's less the start: the outline's first post gives it.
    return f, flat.posts(f, flat.closed_doors())[0][0] - centres[0]


def past_outline(points, f, start):
    """How far past the flat f's outline each point (in the arena, whose start lies at start in the flat) lies (m;
    negative inside). The outline's posts stand on its outer side, out to 2 * flat.OUTLINE_POST."""
    from matplotlib.path import Path as Outline
    o = np.array(f["outline"], float)
    p = np.nan_to_num(np.asarray(points, float).reshape(-1, 2)) + start
    a, ab = o, np.roll(o, -1, 0) - o
    along = np.einsum("pkd,kd->pk", p[:, None] - a[None], ab) / np.maximum(np.einsum("kd,kd->k", ab, ab), 1e-12)
    d = np.linalg.norm(p[:, None] - (a[None] + np.clip(along, 0, 1)[..., None] * ab[None]), axis=2).min(axis=1)
    return np.where(Outline(o).contains_points(p), -d, d)


def past_bands(past, weights=None):
    """How much lies past the outline (past: past_outline's metres; weights: each one's, else 1 each) in the outer
    wall (out to 2 * flat.OUTLINE_POST), from there to 0.5 m and beyond 0.5 m."""
    from spider import flat
    past = np.asarray(past, float).reshape(-1)
    w = np.ones(len(past)) if weights is None else np.asarray(weights, float).reshape(-1)
    wall = 2 * flat.OUTLINE_POST
    return w[(past > 0) & (past <= wall)].sum(), w[(past > wall) & (past <= 0.5)].sum(), w[past > 0.5].sum()


def timed(goals):
    """The goals' rows (time, awake, the frontier's x and y, what the map held there) and how long each held (s)."""
    g = np.array(goals, float).reshape(-1, 5)
    if not len(g):
        return g, np.zeros(0)
    every = np.median(np.diff(g[:, 0])) if len(g) > 1 else forage2d.DT
    return g, np.diff(g[:, 0], append=g[-1, 0] + every)


def kinds(goals, centres):
    """Where the frontier it went for lay while it was awake, in a single flat: the seconds outside the flat's outline,
    in each fixture, a wall or a closed door, on the floor, or with none, and the seconds outside as (how far past
    the outline it lay (m), seconds, what the map held there) rows; None in several flats."""
    found = single_flat(centres)
    if found is None or not goals:
        return None
    f, start = found
    from spider import flat
    boxes = [(x["name"], x["box"]) for x in f["fixtures"] if "box" in x] + [("a wall", w) for w in f["walls"]] + [
        ("a closed door", d["box"]) for d in f["doors"] if d["name"] in flat.closed_doors()]
    g, dt = timed(goals)
    past = past_outline(g[:, 2:4], f, start)
    tally, outside = {}, []
    for (t, awake, x, y, there), d, beyond in zip(g, dt, past):
        if not awake:
            continue
        if np.isnan(x):
            kind = "none"
        elif beyond > 0:
            kind = "outside the flat"
            outside.append((beyond, d, there))
        else:
            kind = next((name for name, (x0, y0, x1, y1) in boxes
                         if x0 <= x + start[0] <= x1 and y0 <= y + start[1] <= y1), "the floor")
        tally[kind] = tally.get(kind, 0.0) + d
    return tally, np.array(outside).reshape(-1, 3)


def without_frontier(goals):
    """The seconds it had no frontier to go for, awake and asleep, and from when on it had none to the end (s; None if
    it had one at its last decision): with --frontier-free, a map whose free floor stops short of a doorway leaves
    none, and the teacher, knowing a plate, then waits rather than explores (experiment 142)."""
    g, dt = timed(goals)
    none, awake = np.isnan(g[:, 2]), g[:, 1] > 0
    since = None
    if len(g) and none[-1]:
        had = np.flatnonzero(~none)
        since = float(g[had[-1] + 1, 0] if len(had) else g[0, 0])
    return float(dt[none & awake].sum()), float(dt[none & ~awake].sum()), since


def pursued(goals, centres):
    """The frontier cells it went for while awake: their centres (m), the seconds it went for each and whether each
    lay outside the flat's outline (in a single flat; else none did)."""
    g, dt = timed(goals)
    keep = (g[:, 1] > 0) & ~np.isnan(g[:, 2])
    index = np.floor((g[keep, 2:4] + fast_reflex.EXTENT) / fast_reflex.CELL).astype(int)
    cells, which = np.unique(index, axis=0, return_inverse=True)
    seconds = np.bincount(which.ravel(), weights=dt[keep], minlength=len(cells))
    centres_m = -fast_reflex.EXTENT + (cells + 0.5) * fast_reflex.CELL
    found = single_flat(centres)
    outside = past_outline(centres_m, *found) > 0 if found is not None else np.zeros(len(cells), bool)
    return centres_m, seconds, outside


def cells_of(grid):
    """The centres (m) of a map's occupied cells."""
    return centres_of(np.asarray(grid) > planner2d.OBSTACLE)


def centres_of(mask):
    """The centres (m) of the cells a mask over the map (GRID * GRID) holds."""
    i, j = np.divmod(np.flatnonzero(mask), fast_reflex.GRID)
    return np.stack([-fast_reflex.EXTENT + (i + 0.5) * fast_reflex.CELL,
                     -fast_reflex.EXTENT + (j + 0.5) * fast_reflex.CELL], axis=1)


def floor_of(brain, k):
    """The reflex brain k's map by kind (each the centres, m, of its cells): free and looked at, free and not, the
    cells it holds an obstacle may be in (above 0, not above OBSTACLE), those looked at that it knows nothing of
    (blind: the look passed a wall, which --occlude-depth makes it do, experiment 140), and the frontier as
    fast_reflex.reach with free (--frontier-free) may find it: not looked at, in a block less than UNLOOKED looked at
    (or given up; with --frontier-border, or beside such a block), no obstacle, and free or beside a free cell (reach's
    way goes on only from those)."""
    n, block = fast_reflex.GRID, planner2d.BLOCK
    g, looked = np.asarray(brain.grid[k], float).reshape(n, n), np.asarray(brain.looked[k], float).reshape(n, n)
    if hasattr(brain, "counts"):
        counts = np.asarray(brain.counts[k], float).reshape(n // block, n // block)
    else:
        counts = (looked > 0).reshape(n // block, block, n // block, block).sum(axis=(1, 3))
    free = g < 0
    beside = np.zeros_like(free)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            beside[max(di, 0):n + min(di, 0), max(dj, 0):n + min(dj, 0)] |= \
                free[max(-di, 0):n + min(-di, 0), max(-dj, 0):n + min(-dj, 0)]
    open_block = np.repeat(np.repeat(counts < planner2d.UNLOOKED * block * block, block, 0), block, 1)
    flags = getattr(brain, "flags", ())
    if len(flags) > 35 and flags[35] == 1:
        beside_open = open_block.copy()
        beside_open[1:] |= open_block[:-1]
        beside_open[:-1] |= open_block[1:]
        beside_open[:, 1:] |= open_block[:, :-1]
        beside_open[:, :-1] |= open_block[:, 1:]
        open_block = beside_open
    frontier = (looked == 0) & open_block & (g <= planner2d.OBSTACLE) & beside
    return {"looked": centres_of((free & (looked > 0)).ravel()), "unlooked": centres_of((free & (looked == 0)).ravel()),
            "maybe": centres_of(((g > 0) & (g <= planner2d.OBSTACLE)).ravel()),
            "blind": centres_of(((g == 0) & (looked > 0)).ravel()), "frontier": centres_of(frontier.ravel())}


def diagnose(args):
    planner2d.limit_threads(2)
    args = planner2d.settings(args.brain, args)
    model = planner2d.Model(args.model, args.device)
    params = planner2d.brain_params(args)
    planner2d.make_oracle, planner2d.make_reflex = spied(planner2d.make_oracle), spied(planner2d.make_reflex)
    seeds, k = planner2d.score_batch(args.seed, args.episodes, args.first)
    seen["k"] = k
    stats = {}
    fitness, track = planner2d.run(model, params, seeds, args, record="light", robust=not args.nominal,
                                   device=args.device, stats=stats, sight=True)
    t = {key: np.asarray(v)[k] for key, v in track.items()}
    pos, battery, touched, asleep, gone = t["pos"], t["battery"], t["touched"], t["asleep"], t["gone"]
    centres, radii = seen["centres"][k], seen["radii"][k]
    docks, pad = np.asarray(seen["truth"]["dock"])[k], float(np.ravel(seen["truth"]["pad"])[0])
    alive = battery > 0
    every = round(30 / forage2d.DT)
    print(f"score {np.ravel(fitness)[k]:.6g}, lived {alive.sum() * forage2d.DT:.1f} s, touching "
          f"{touched.sum() * forage2d.DT:.1f} s, {np.ravel(stats['blows'])[k]:.0f} blows, {t['ate'].sum()} meals; plates "
          + ", ".join(f"{q}: ({x:.2f}, {y:.2f})" for q, (x, y) in enumerate(docks)))
    print("    t      x      y battery asleep touching (s)  dark (s) of each charger")
    for s in range(0, len(battery), every):
        print(f"{s * forage2d.DT:5.0f} {pos[s, 0]:6.2f} {pos[s, 1]:6.2f} {battery[s]:7.3f} {int(asleep[s]):6d} "
              f"{touched[s:s + every].sum() * forage2d.DT:12.1f}  {np.round(gone[s]).tolist()}")
        if battery[s] <= 0:
            break
    agent = seen["agent"]
    brain = agent if hasattr(agent, "grid") else getattr(agent, "brain", None)
    cells = cells_of(brain.grid[k]) if brain is not None else np.zeros((0, 2))
    floor = floor_of(brain, k) if brain is not None and hasattr(brain, "looked") else None
    real = radii > 0
    off = lambda c: (np.linalg.norm(c[:, None] - centres[real][None], axis=2) - radii[real][None]).min(axis=1)
    bands = lambda c: ", ".join(f"{lo:g}-{hi:g} m {np.mean((off(c) >= lo) & (off(c) < hi)):.0%}"
                                for lo, hi in ((-9, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 99)))
    if len(cells):
        print(f"the map: {len(cells)} occupied cells; from the nearest true surface: " + bands(cells))
    if floor is not None:
        print(f"the map's free cells: {len(floor['looked'])} looked at, {len(floor['unlooked'])} not; "
              f"{len(floor['maybe'])} that may hold an obstacle; {len(floor['blind'])} unknown cells looked at; "
              f"{len(floor['frontier'])} frontier cells"
              + (": from the nearest true surface " + bands(floor["frontier"]) if len(floor["frontier"]) else ""))
        flat_of = single_flat(centres)
        if flat_of is not None:
            from spider import flat
            counted = lambda c: ", ".join(f"{v:.0f}" for v in past_bands(past_outline(c, *flat_of)))
            print(f"the map past the outline (in the outer wall 0-{2 * flat.OUTLINE_POST:g} m, "
                  f"{2 * flat.OUTLINE_POST:g}-0.5 m, beyond 0.5 m): free cells "
                  + counted(np.concatenate([floor["looked"], floor["unlooked"]])) + "; unknown cells looked at "
                  + counted(floor["blind"]) + "; frontier cells " + counted(floor["frontier"]))
    last = decision(brain, k) if brain is not None and hasattr(brain, "sensed") else None
    if last is not None:
        where = lambda p: "none" if p is None else f"({p[0]:.2f}, {p[1]:.2f})"
        print(f"the last decision: at {where(last['at'])}, heading {np.degrees(last['heading']):.0f} deg, battery "
              f"{brain.sensed[k][2]:.3f}; the plate held lit {where(last['plate'])}, the frontier "
              f"{where(last['block'])}; the way's first steps toward "
              + ("none" if last["way"] is None else f"{np.degrees(last['way']):.0f} deg")
              + (f"; the teacher's state {np.round(brain.tutor[k], 3).tolist()}" if brain.tutor.shape[1] else ""))
    found = kinds(seen.get("goals", []), centres)
    if found:
        tally, outside = found
        total = sum(tally.values())
        print(f"the frontier it went for while awake ({total:.0f} s): " + ", ".join(
            f"{kind} {v:.0f} s ({v / total:.0%})" for kind, v in sorted(tally.items(), key=lambda a: -a[1])))
        if len(outside):
            from spider import flat
            wall = 2 * flat.OUTLINE_POST
            in_wall, mid, beyond = past_bands(outside[:, 0], outside[:, 1])
            print(f"of it outside the flat, past the outline: in the outer wall (0-{wall:g} m) {in_wall:.0f} s, "
                  f"{wall:g}-0.5 m {mid:.0f} s, beyond 0.5 m {beyond:.0f} s; where the map held it "
                  + ", ".join(f"{kind} {v:.0f} s" for kind, v in by_held(outside[:, [2, 1]]).items()))
        g, dt = timed(seen["goals"])
        mine = (g[:, 1] > 0) & ~np.isnan(g[:, 2])
        print("all of it, where the map held it " + ", ".join(
            f"{kind} {v:.0f} s" for kind, v in by_held(np.stack([g[mine, 4], dt[mine]], axis=1)).items()))
    if seen.get("goals") and getattr(brain, "frontier", False):
        awake, asleep, since = without_frontier(seen["goals"])
        print(f"no frontier to go for: awake {awake:.0f} s, asleep {asleep:.0f} s"
              + (f"; none from {since:.0f} s on" if since is not None else ""))
    targets = pursued(seen.get("goals", []), centres) if seen.get("targets") else None
    draw(args.gif, pos[alive], touched & alive, centres[real], radii[real], cells, docks, pad, gone[alive][-1], last,
         floor, targets)
    print(args.gif)


def draw(path, way, touched, centres, radii, cells, docks, pad, dark, last=None, floor=None, targets=None):
    """The PNG: the true posts (grey), the map's occupied cells (red) and, with floor (floor_of), its free cells looked
    at (pale blue) and not (yellow), those that may hold an obstacle (pink), the unknown ones looked at (lavender) and
    the frontier (orange squares); with targets (pursued, --targets) the frontier cells it went for while awake, over
    its way (dots, bigger the longer it went for them: magenta outside the flat, teal in it)."""
    lo, hi = np.min(centres - radii[:, None], axis=0) - 0.2, np.max(centres + radii[:, None], axis=0) + 0.2
    if last is not None and last["target"] is not None:
        lo, hi = np.minimum(lo, np.array(last["target"]) - 0.3), np.maximum(hi, np.array(last["target"]) + 0.3)
    size = 1200
    scale = size / float(np.max(hi - lo))
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    xy = lambda p: ((p[0] - lo[0]) * scale, size - (p[1] - lo[1]) * scale)
    for c, r in zip(centres, radii):
        (x, y), rr = xy(c), r * scale
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill="#bbbbbb")
    h = fast_reflex.CELL * scale / 2
    for kind, colour in (("looked", "#bbdefb"), ("unlooked", "#fff176"), ("maybe", "#f8bbd0"), ("blind", "#d1c4e9")):
        for c in floor[kind] if floor is not None else ():
            x, y = xy(c)
            d.rectangle([x - h, y - h, x + h, y + h], fill=colour)
    for c in cells:
        x, y = xy(c)
        d.rectangle([x - h, y - h, x + h, y + h], fill="#d32f2f")
    for c in floor["frontier"] if floor is not None else ():
        x, y = xy(c)
        d.rectangle([x - h, y - h, x + h, y + h], outline="#ef6c00", width=2)
    for s in range(1, len(way)):
        f = s / len(way)
        d.line([xy(way[s - 1]), xy(way[s])], fill=(int(255 * f), 0, int(255 * (1 - f))), width=2)
    for s in np.flatnonzero(touched[:len(way)]):
        x, y = xy(way[s])
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill="black")
    for c, seconds, outside in zip(*targets) if targets is not None else ():
        (x, y), rr = xy(c), 2 + min(8.0, np.sqrt(seconds))
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill="#d81b60" if outside else "#00897b")
    for q, (c, g) in enumerate(zip(docks, dark)):
        (x, y), rr = xy(c), pad * scale
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline="#9e9e9e" if g else "#f9a825", width=3)
        d.text((x + 6, y + 6), str(q), fill="black")
    if last is not None and last["target"] is not None:
        x, y = xy(last["target"])
        d.rectangle([x - 7, y - 7, x + 7, y + 7], outline="#1e88e5", width=3)
    if last is not None and last["way"] is not None:
        (px, py), a = last["at"], last["way"]
        d.line([xy((px, py)), xy((px + 0.6 * np.cos(a), py + 0.6 * np.sin(a)))], fill="#2e7d32", width=4)
    x, y = xy(way[-1])
    d.line([x - 8, y - 8, x + 8, y + 8], fill="black", width=3)
    d.line([x - 8, y + 8, x + 8, y - 8], fill="black", width=3)
    img.save(path)


if __name__ == "__main__":
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--targets", action="store_true")
    mine, rest = own.parse_known_args()
    seen["targets"] = mine.targets
    planner2d.film = diagnose
    sys.argv[1:] = ["film"] + rest
    planner2d.main()
