"""Whether the brain's map held what it struck (experiment 109). It runs planner2d score's arenas as score does (its
arguments, both worlds, in its batches: the same arenas and noise) and takes each blow (as forage2d counts them, see
deaths.blows_of): where the body touched the true walls or posts then (the nearest point of their surfaces to its
centre), whether that was a post or the arena's walls, and whether the brain's map, as at its last decision at or
before the blow, held an obstacle within a cell of that point. If it did not, its senses or its map failed it; if it
did, its way or its control did.

The point is taken into the brain's own frame: its pose relative to the body's true pose at that decision, turned by
the heading the brain was off by and put at the pose it believed it had. Its pose is perfect odometry for now
(forage2d gives the brain the true pose), so the frames agree and the pose error is 0; the error is kept in case that
changes. Its map is in the world's coordinates from the start (fast_reflex.cell; --know-walls puts the true posts in it
as they are).

The map is kept only where it is needed: at a decision where the robot has touched something since the one before
(forage2d's bumped: every blow touches), the obstacle cells within NEAR of where the brain held it stood at the one
before, before this decision changes them; and at the end those of its last decision. Only fast_reflex's brains (the
reflex, or its teacher with --teach) have the map it reads.

It writes OUT/blows.tsv, a row a blow (the contact in the brain's frame, the distance from it to the nearest obstacle
cell within NEAR of the robot, inf if none, and the pose error), and OUT/arenas.tsv, a row an arena and world (score's
fitness to check against its --each, the blows and how many its map held), and prints a summary a world:

    SPIDER_FLAT=worlds/train/5.json python -m spider.blows runs/exp109/D runs/exp93-memory/champion.npz --teach
        --episodes 16 --first 0 --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ... --camera-walls
"""
import math
import os
import sys
import time

import numpy as np

from spider import deaths, fast_reflex, forage2d, map_diag, planner2d, world2d

# How far (m) from where the brain held it stood at a decision its map's obstacle cells are kept: more than the body's
# radius and margin and a decision's walk.
NEAR = 1.5
COLUMNS = ("world", "seed", "time", "struck", "x", "y", "gap", "brain_x", "brain_y", "on_map", "distance",
           "pose_error", "heading_error")
# Per robot (the batch numbers it k) and decision step: the obstacle cells its map held near it then (flat indices of
# the grid) and the pose it believed it had (x, y, heading).
kept = {}


class Watcher(map_diag.Spy):
    """map_diag's Spy that also keeps each robot's map near it at the decisions before which it touched something, and
    the posts' radii (step, radii) at each change (forage2d raises a barrier's)."""

    def __init__(self, agent):
        super().__init__(agent)
        object.__setattr__(self, "last", None)
        object.__setattr__(self, "changes", [])

    def __call__(self, o):
        step = round(float(o["time"]) / forage2d.DT)
        radii = np.asarray(o["truth"]["radii"])
        if not self.changes or not np.array_equal(self.changes[-1][1], radii):
            self.changes.append((step, radii.copy()))
        if self.last is not None:
            for k in np.flatnonzero(np.asarray(o["bumped"], bool)):
                self.keep(k)
        command = super().__call__(o)
        pose = np.concatenate([np.asarray(o["pos"], float), np.asarray(o["heading"], float)[:, None]], axis=1)
        object.__setattr__(self, "last", (step, pose))
        return command

    def keep(self, k):
        step, pose = self.last
        kept[k, step] = (near_cells(self.agent.grid[k], *pose[k, :2]), pose[k].copy())

    def finish(self):
        """Keeps every robot's map as at its last decision."""
        for k in range(len(self.last[1])):
            if (k, self.last[0]) not in kept:
                self.keep(k)


def watched(make):
    def made(*args, **kwargs):
        agent = make(*args, **kwargs)
        if not isinstance(agent, fast_reflex.FastReflex):
            raise SystemExit(f"spider.blows reads fast_reflex's map; {type(agent).__name__} has none (only the reflex, "
                             f"or its teacher with --teach)")
        map_diag.seen["agent"] = agent
        map_diag.seen["watcher"] = Watcher(agent)
        return map_diag.seen["watcher"]

    return made


def near_cells(grid, x, y):
    """The flat indices of the map's obstacle cells (grid > OBSTACLE) within NEAR of (x, y)."""
    r = math.ceil(NEAR / fast_reflex.CELL)
    i = math.floor((x + fast_reflex.EXTENT) / fast_reflex.CELL)
    j = math.floor((y + fast_reflex.EXTENT) / fast_reflex.CELL)
    i0, i1 = max(i - r, 0), min(i + r + 1, fast_reflex.GRID)
    j0, j1 = max(j - r, 0), min(j + r + 1, fast_reflex.GRID)
    if i0 >= i1 or j0 >= j1:
        return np.zeros(0, np.int32)
    patch = grid.reshape(fast_reflex.GRID, fast_reflex.GRID)[i0:i1, j0:j1]
    a, b = np.nonzero(patch > planner2d.OBSTACLE)
    return ((a + i0) * fast_reflex.GRID + b + j0).astype(np.int32)


def contact(pos, half, centres, radii):
    """Where a body at pos touches: the nearest point of the posts' surfaces (radii > 0) and the arena's walls (the
    square of half side half), whether it is a post's ("post") or the walls' ("walls"), and its distance from the
    body's edge (m; about 0 in touch, negative inside)."""
    real = radii > 0
    d = pos - centres[real]
    dist = np.linalg.norm(d, axis=1)
    off = dist - radii[real]
    edge = half - np.abs(pos)
    axis = int(edge.argmin())
    if len(off) and off.min() <= edge[axis]:
        p = int(off.argmin())
        point = centres[real][p] + d[p] / max(dist[p], 1e-9) * radii[real][p]
        return point, "post", off[p] - world2d.RADIUS
    point = pos.copy()
    point[axis] = math.copysign(half, pos[axis])
    return point, "walls", edge[axis] - world2d.RADIUS


def to_brain(point, true_pose, believed):
    """A point (the world's frame) in the brain's: its place relative to the true pose (x, y, heading) turned by the
    heading's error and put at the believed pose."""
    turn = believed[2] - true_pose[2]
    c, s = math.cos(turn), math.sin(turn)
    dx, dy = point - true_pose[:2]
    return believed[:2] + np.array([c * dx - s * dy, s * dx + c * dy])


def on_map(cells, point):
    """Whether one of the obstacle cells (flat indices of the grid) is the point's cell or a neighbour of it, and the
    distance (m) from the point to the nearest one's centre (inf if none)."""
    if not len(cells):
        return False, math.inf
    i, j = np.divmod(cells.astype(np.int64), fast_reflex.GRID)
    pi = math.floor((point[0] + fast_reflex.EXTENT) / fast_reflex.CELL)
    pj = math.floor((point[1] + fast_reflex.EXTENT) / fast_reflex.CELL)
    held = bool(((np.abs(i - pi) <= 1) & (np.abs(j - pj) <= 1)).any())
    x, y = -fast_reflex.EXTENT + (i + 0.5) * fast_reflex.CELL, -fast_reflex.EXTENT + (j + 0.5) * fast_reflex.CELL
    return held, float(np.hypot(x - point[0], y - point[1]).min())


def radii_at(changes, step):
    """The posts' radii as they were at a step, from (step, radii) at each change, the first at step 0."""
    return [r for s, r in changes if s <= step][-1]


def arena_blows(t, k, half, centres, changes, every):
    """Each blow of robot k (its light track t) as a row (without world and seed)."""
    rows = []
    for s in np.flatnonzero(deaths.blows_of(t)):
        point, struck, gap = contact(t["pos"][s], half, centres, radii_at(changes, s))
        d = s // every * every
        cells, believed = kept[k, d]
        true_pose = (np.array([*t["pos"][d - 1], t["heading"][d - 1]]) if d > 0 else believed)
        mine = to_brain(point, true_pose, believed)
        held, distance = on_map(cells, mine)
        rows.append({"time": s * forage2d.DT, "struck": struck, "x": point[0], "y": point[1], "gap": gap,
                     "brain_x": mine[0], "brain_y": mine[1], "on_map": "yes" if held else "no", "distance": distance,
                     "pose_error": float(np.linalg.norm(believed[:2] - true_pose[:2])),
                     "heading_error": abs(fast_reflex.wrap(believed[2] - true_pose[2]))})
    return rows


def blows(args, out):
    os.makedirs(out, exist_ok=True)
    if args.threads:
        planner2d.limit_threads(args.threads)
    args = planner2d.settings(args.brain, args)
    model = planner2d.Model(args.model, args.device)
    params = planner2d.brain_params(args)
    planner2d.make_oracle = watched(planner2d.make_oracle)
    planner2d.make_reflex = watched(planner2d.make_reflex)
    first = planner2d.EPISODE_BASE + args.first
    seeds = list(range(first, first + args.episodes)) if args.episodes else planner2d.TEST_SEEDS
    every = round(world2d.DECIDE / forage2d.DT)
    rows, arenas = [], []
    for robust in (False, True):
        world = "robust" if robust else "nominal"
        for start in range(0, len(seeds), planner2d.SCORE_BATCH):
            batch = seeds[start:start + planner2d.SCORE_BATCH]
            map_diag.seen.clear()
            kept.clear()
            stats = {}
            began = time.time()
            fitness, track = planner2d.run(model, params, batch, args, record="light", robust=robust,
                                           device=args.device, stats=stats, sight=True)
            watcher = map_diag.seen["watcher"]
            watcher.finish()
            changes = watcher.changes
            truth = map_diag.seen["truth"]
            for k, seed in enumerate(batch):
                t = {key: np.asarray(v)[k] for key, v in track.items()}
                counted = int(np.ravel(stats["blows"])[k])
                mine = arena_blows(t, k, float(truth["half"][k]), map_diag.seen["centres"][k],
                                   [(s, r[k]) for s, r in changes], every)
                if counted != len(mine):
                    print(f"{world} {seed}: {len(mine)} blows from the track, forage2d counted {counted}")
                rows += [{"world": world, "seed": seed, **row} for row in mine]
                held = sum(row["on_map"] == "yes" for row in mine)
                arenas.append({"world": world, "seed": seed, "fitness": f"{np.ravel(fitness)[k]:.6g}",
                               "blows": len(mine), "on_map": held})
                print(f"{world} {seed}: fitness {np.ravel(fitness)[k]:.6g}, {len(mine)} blows, {held} on its map",
                      flush=True)
            print(f"{world} batch of {len(batch)} arenas: {time.time() - began:.0f} s, {len(kept)} maps kept "
                  f"({sum(c.nbytes for c, _ in kept.values()) / 1e6:.1f} MB)", flush=True)
            del track
            kept.clear()
    with open(os.path.join(out, "blows.tsv"), "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            f.write("\t".join(v if isinstance(v, str) else str(v) if isinstance(v, (int, np.integer)) else f"{v:.6g}"
                              for v in (row[c] for c in COLUMNS)) + "\n")
    with open(os.path.join(out, "arenas.tsv"), "w") as f:
        f.write("world\tseed\tfitness\tblows\ton_map\n")
        f.writelines(f"{a['world']}\t{a['seed']}\t{a['fitness']}\t{a['blows']}\t{a['on_map']}\n" for a in arenas)
    for world in ("nominal", "robust"):
        mine = [r for r in rows if r["world"] == world]
        episodes = sum(a["world"] == world for a in arenas)
        share = lambda some: (f"{np.mean([r['on_map'] == 'yes' for r in some]):.0%} of {len(some)}" if some
                              else "none")
        print(f"{world}: {episodes} episodes, {len(mine) / max(episodes, 1):.1f} blows an episode; on its map "
              f"{share(mine)}; posts {share([r for r in mine if r['struck'] == 'post'])}, walls "
              f"{share([r for r in mine if r['struck'] == 'walls'])}; pose error up to "
              f"{max((r['pose_error'] for r in mine), default=0.0):.3g} m")


if __name__ == "__main__":
    out = sys.argv.pop(1)
    planner2d.score = lambda args: blows(args, out)
    sys.argv[1:1] = ["score"]
    planner2d.main()
