"""Why the episodes that die die (experiment 105). It runs planner2d score's arenas as score does (its arguments, both
worlds, in its batches: the same arenas and noise) and takes each episode that dies from its last wake to its death:
when it last ate and woke, its battery then and how far that carries it walking straight ahead at full speed, the way
from where it woke to each plate lit then over the true walls and posts (its body's radius off them), how far it walked
after that, how long it touched, its blows, and whether it died asleep. Each death gets the first class it fits:

    asleep        it died asleep;
    out of reach  no plate lit at its last wake was within its reach by the true way;
    stuck         in its last STUCK_SPAN s alive it touched at least STUCK_SHARE of the time;
    astray        the rest: a lit plate within reach and few touches, yet it did not get there.

It writes OUT/deaths.tsv, a row an arena and world (those that live too, with score's fitness to check against its
--each), and map_diag's PNG of each death's way from its last wake (its map's cells at the end, the plates as at its
death) as OUT/WORLD-SEED.png:

    SPIDER_FLAT=worlds/train/5.json python -m spider.deaths runs/exp105/5 runs/exp93-memory/champion.npz --teach
        --episodes 16 --first 0 --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ...
"""
import heapq
import math
import os
import sys

import numpy as np

from spider import forage2d, map_diag, oracle, planner2d, world2d

STUCK_SPAN = 300.0
STUCK_SHARE = 0.25
COLUMNS = ("world", "seed", "fitness", "lived", "class", "meals", "last_meal", "wake", "battery", "reach", "lit",
           "way", "walked", "touching", "blows", "stuck_share", "nearest_lit", "slept_at", "slept_plate", "slept_lit")


def way_lengths(half, centres, radii, start, targets, within):
    """The shortest way (m) from start to within `within` of each target over oracle's grid of the arena (8
    neighbours: up to 8 % longer than the straight way), the body's radius off every wall and post; inf where none.
    Starting where the body overlaps something, it sets off from the nearest free cell."""
    size, gap = oracle.Oracle.gaps(half, centres, radii)
    free = gap >= world2d.RADIUS
    xs = -half + oracle.GRID * np.arange(size)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    if not free.any():
        return np.full(len(targets), np.inf)
    off = np.where(free, np.hypot(x - start[0], y - start[1]), np.inf)
    i0, j0 = np.unravel_index(np.argmin(off), off.shape)
    dist = np.full((size, size), np.inf)
    dist[i0, j0] = off[i0, j0]
    heap = [(dist[i0, j0], i0, j0)]
    steps = [(di, dj, oracle.GRID * math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for di, dj, length in steps:
            a, b = i + di, j + dj
            if 0 <= a < size and 0 <= b < size and free[a, b] and d + length < dist[a, b]:
                dist[a, b] = d + length
                heapq.heappush(heap, (d + length, a, b))
    return np.array([dist[np.hypot(x - tx, y - ty) < within].min(initial=np.inf) for tx, ty in targets])


def blows_of(t):
    """Its blows as forage2d counts them: the steps where it stops against something at HIT_SPEED or faster, awake,
    not stopped the step before."""
    impact = t["impact"]
    before = np.concatenate([[-1.0], impact[:-1]])
    alive = np.concatenate([[True], t["battery"][:-1] > 0])
    return (impact >= forage2d.HIT_SPEED) & (before < 0) & alive & ~t["asleep"]


def classify(died_asleep, lit, ways, reach, stuck_share):
    if died_asleep:
        return "asleep"
    if not (lit & (ways <= reach)).any():
        return "out of reach"
    if stuck_share >= STUCK_SHARE:
        return "stuck"
    return "astray"


def death(t, docks, pad, half, centres, radii, life):
    """An arena's death from its last wake (forage2d's light track of it), or None if it lives."""
    battery, pos, touched, asleep, gone = t["battery"], t["pos"], t["touched"], t["asleep"].astype(bool), t["gone"]
    alive = battery > 0
    if alive.all():
        return None
    end = int(np.argmin(alive))
    woke = np.flatnonzero(asleep[:end - 1] & ~asleep[1:end]) + 1
    wake = int(woke[-1]) if len(woke) else 0
    lit = gone[wake] <= 0
    ways = way_lengths(half, centres, radii, pos[wake], docks, pad)
    reach = battery[wake] * life / forage2d.drain(np.array([0.0, 1.0, 0.0])) * world2d.FORWARD
    span = min(end, round(STUCK_SPAN / forage2d.DT))
    share = float(touched[end - span:end].mean())
    meals = np.flatnonzero(t["ate"][:end])
    near = np.linalg.norm(pos[wake:end, None] - docks[None], axis=2)
    near = np.where(gone[wake:end] <= 0, near, np.inf).min(initial=np.inf)
    died_asleep = bool(asleep[end - 1])
    row = {"class": classify(died_asleep, lit, ways, reach, share), "meals": len(meals),
           "last_meal": meals[-1] * forage2d.DT if len(meals) else -1.0, "wake": wake * forage2d.DT,
           "battery": battery[wake], "reach": reach, "lit": ",".join(map(str, np.flatnonzero(lit))) or "-",
           "way": ways[lit].min(initial=np.inf), "walked": np.linalg.norm(np.diff(pos[wake:end], axis=0), axis=1).sum(),
           "touching": touched[wake:end].sum() * forage2d.DT, "blows": int(blows_of(t)[wake:end].sum()),
           "stuck_share": share, "nearest_lit": near, "slept_at": -1.0, "slept_plate": np.nan, "slept_lit": "-"}
    if died_asleep:
        fell = np.flatnonzero(~asleep[:end - 1] & asleep[1:end]) + 1
        s = int(fell[-1]) if len(fell) else 0
        d = np.linalg.norm(docks - pos[s], axis=1)
        q = int(d.argmin())
        row.update(slept_at=s * forage2d.DT, slept_plate=d[q], slept_lit="yes" if gone[s, q] <= 0 else "no")
    return row, wake, end


def deaths(args, out):
    os.makedirs(out, exist_ok=True)
    if args.threads:
        planner2d.limit_threads(args.threads)
    args = planner2d.settings(args.brain, args)
    model = planner2d.Model(args.model, args.device)
    params = planner2d.brain_params(args)
    planner2d.make_oracle = map_diag.spied(planner2d.make_oracle)
    planner2d.make_reflex = map_diag.spied(planner2d.make_reflex)
    first = planner2d.EPISODE_BASE + args.first
    seeds = list(range(first, first + args.episodes)) if args.episodes else planner2d.TEST_SEEDS
    rows = []
    for robust in (False, True):
        world = "robust" if robust else "nominal"
        for start in range(0, len(seeds), planner2d.SCORE_BATCH):
            batch = seeds[start:start + planner2d.SCORE_BATCH]
            map_diag.seen.clear()
            stats = {}
            fitness, track = planner2d.run(model, params, batch, args, record="light", robust=robust,
                                           device=args.device, stats=stats, sight=True)
            truth, agent = map_diag.seen["truth"], map_diag.seen["agent"]
            brain = agent if hasattr(agent, "grid") else getattr(agent, "brain", None)
            pad = float(np.ravel(truth["pad"])[0])
            for k, seed in enumerate(batch):
                t = {key: np.asarray(v)[k] for key, v in track.items()}
                counted, blows = int(np.ravel(stats["blows"])[k]), int(blows_of(t).sum())
                if counted != blows:
                    print(f"{world} {seed}: {blows} blows from the track, forage2d counted {counted}")
                docks, half = np.asarray(truth["dock"])[k], float(truth["half"][k])
                centres, radii = map_diag.seen["centres"][k], map_diag.seen["radii"][k]
                row = {"world": world, "seed": seed, "fitness": f"{np.ravel(fitness)[k]:.6g}",
                       "lived": (t["battery"] > 0).sum() * forage2d.DT, "class": "lives"}
                got = death(t, docks, pad, half, centres, radii, args.life)
                if got is not None:
                    more, wake, end = got
                    row.update(more)
                    real = radii > 0
                    cells = map_diag.cells_of(brain.grid[k]) if brain is not None else np.zeros((0, 2))
                    map_diag.draw(os.path.join(out, f"{world}-{seed}.png"), t["pos"][wake:end], t["touched"][wake:end],
                                  centres[real], radii[real], cells, docks, pad, t["gone"][end - 1])
                    print(f"{world} {seed}: {row['class']}, dead at {row['lived']:.0f} s; {row['meals']} meals, the last at "
                          f"{row['last_meal']:.0f} s; woke at {row['wake']:.0f} s with {row['battery']:.2f} (reach "
                          f"{row['reach']:.0f} m), plates lit {row['lit']} (the nearest by the way {row['way']:.1f} m); "
                          f"walked {row['walked']:.1f} m, touching {row['touching']:.0f} s, {row['blows']} blows, "
                          f"{row['stuck_share']:.0%} of its last {STUCK_SPAN:.0f} s; came within "
                          f"{row['nearest_lit']:.2f} m of a lit plate" + (
                              f"; asleep from {row['slept_at']:.0f} s, {row['slept_plate']:.2f} m from a plate "
                              f"{'lit' if row['slept_lit'] == 'yes' else 'dark'} then" if row["class"] == "asleep" else ""),
                          flush=True)
                rows.append(row)
            del track
    with open(os.path.join(out, "deaths.tsv"), "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            f.write("\t".join(v if isinstance(v, str) else str(v) if isinstance(v, int) else f"{v:.6g}"
                              for v in (row.get(c, "") for c in COLUMNS)) + "\n")
    for world in ("nominal", "robust"):
        mine = [r for r in rows if r["world"] == world]
        dead = [r for r in mine if r["class"] != "lives"]
        print(f"{world}: {len(dead)} of {len(mine)} die: " + ", ".join(
            f"{c} {sum(r['class'] == c for r in dead)}" for c in ("asleep", "out of reach", "stuck", "astray")))


if __name__ == "__main__":
    out = sys.argv.pop(1)
    planner2d.score = lambda args: deaths(args, out)
    sys.argv[1:1] = ["score"]
    planner2d.main()
