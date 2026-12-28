"""Why the episodes that die die (experiment 105). It runs planner2d score's arenas as score does (its arguments, both
worlds, in its batches: the same arenas and noise) and takes each episode that dies from its last wake to its death:
when it last ate and woke, its battery then and how far that carries it walking straight ahead at full speed, the way
from where it woke to each plate lit then over the true walls and posts (its body's radius off them), the plate nearest
where it woke and whether that plate was lit then (lying on its plate gone dark, experiment 147), how far it walked
after that, how long it touched, its blows, and whether it died asleep. Each death gets the first class it fits:

    asleep        it died asleep;
    out of reach  no plate lit at its last wake was within its reach by the true way;
    stuck         in its last STUCK_SPAN s alive it touched at least STUCK_SHARE of the time;
    astray        the rest: a lit plate within reach and few touches, yet it did not get there.

Where it died it also takes what it was making for, from its brain as it was then: the plate its memory held lit
nearest in a straight line (as fast_reflex.step picks it), whether that plate was lit, its true way from there, the
robot's own way to it over its map then and how many of that way's cells its map held as obstacles (more than none:
the map holds the plate cut off, issue 49), its straight distance from where it last woke (the walk --lit-afford
prices), and the plate lit then nearest by the true way. And from its last wake how long a plate lit then had its tag
in the camera's sight, which plates, and how long its camera saw a tag (sight). With --frontier-reach, also whether
its map still held a frontier there (frontier_left): a robot that lies down with none left never gets up for one, as
lying it looks at nothing new (experiment 159's films).

It writes OUT/deaths.tsv, a row an arena and world (those that live too, with score's fitness to check against its
--each, and in every row its whole life's meals, metres walked (lifelong), LIFE_STATS and STORE);
OUT/plates.tsv, a row a plate, arena and world: the plate's true way from the start, when the robot's memory first knew
it (s; inf: never; what it explores, experiment 147), when its map first held the floor before the plate's tag looked
(floor_at, s; inf: never; its frontier no longer leads there, issue 53), how long the plate was lit while so held and
not yet known (missed, s), and how long before its memory knew it, its death or the end it stood, awake and the plate
lit, where a turn would have brought the tag into the camera's sight (placed, s; placed_at, the first time, s), and how
long the tag was in its sight (faced, s; experiment 189); map_diag's PNG of each death's way from its last wake (its
map's cells when it died, the plates as at its death) as OUT/WORLD-SEED.png; and a fast_reflex brain's map then as
OUT/WORLD-SEED.npz (grid, looked, counts, pos, heading, flags, time; and the truth: the posts' centres and radii, the
plates' docks and gone), to look into offline:

    SPIDER_FLAT=worlds/train/5.json python -m spider.deaths runs/exp105/5 runs/exp93-memory/champion.npz --teach
        --episodes 16 --first 0 --reserve 0.5 --apart --gap 1 --sleep --real --seconds 1800 ...
"""
import math
import os
import sys

import numpy as np

from spider import fast_reflex, forage2d, map_diag, oracle, planner2d, plate_sight, world2d

STUCK_SPAN = 300.0
STUCK_SHARE = 0.25
CLASSES = ("asleep", "out of reach", "stuck", "astray")
# What score's stats (forage2d.run's, as in its --each tables) tell of each arena's whole life, in every row: the
# energy taken from the chargers and spent (batteries; the energy is taken - spent less the touching and blows'
# price), what was left in the chargers' store at the end (issue 54), the time asleep, the share of the floor looked
# at, and the touching awake and the blows' weight that are priced.
LIFE_STATS = ("taken", "spent", "left", "asleep", "seen", "contact_awake", "hits")
# With the doors opening and shutting (forage2d.DOORS), also how many times they did.
LIFE_STATS += ("doors",) if forage2d.DOORS is not None else ()
# The chargers' store at the start and as the life ended, its death or the end (forage2d.run's stats): the fitness plus
# the second less the first is the energy with the chargers' store kept (issue 54).
STORE = ("stocked", "left_life")
COLUMNS = ("world", "seed", "fitness", "lived", "class", "meals", "last_meal", "wake", "battery", "reach", "lit",
           "way", "walked", "touching", "blows", "stuck_share", "nearest_lit", "slept_at", "slept_plate", "slept_lit",
           "goal", "goal_lit", "goal_straight", "goal_way", "own_way", "crossed", "best", "best_way", "in_sight",
           "in_sight_plates", "saw", "woke_plate", "woke_lit", "goal_from_wake", "frontier", "frontier_loose",
           "walked_life") + LIFE_STATS + STORE
# Each robot's brain as it was at its first decision dead (a robot the batch numbers k): when, where it stood (its
# brain's pose), its map and its memory of the plates.
at_death = {}
# When each robot's memory first knew each plate: "times", s from the start (inf: not yet) by robot and memory slot
# (fast_reflex's: the tag's number). By robot and plate: "floor", when its map first held the floor before the plate's
# tag looked (the blocks plate_sight.OUT out, so that its frontier no longer leads there; issue 53), and "missed", the
# s the plate was lit while so held and its memory did not yet know it.
known_at = {}
PLATE_COLUMNS = ("world", "seed", "plate", "way", "known_at", "floor_at", "missed", "placed", "placed_at", "faced")


class Mourner(map_diag.Spy):
    """map_diag's Spy that also keeps each robot's brain (a fast_reflex one's map and memory) as it died, and when its
    memory first knew each plate."""

    def __call__(self, o):
        brain = self.agent if hasattr(self.agent, "grid") else getattr(self.agent, "brain", None)
        if brain is not None and hasattr(brain, "food") and "alive" in o:
            for k in np.flatnonzero(~np.asarray(o["alive"], bool)):
                if k not in at_death:
                    at_death[k] = {"time": float(o["time"]), "pos": np.array(o["pos"][k], float),
                                   "grid": brain.grid[k].copy(), "food": brain.food[k].copy(),
                                   "known": brain.known[k].copy(), "until": brain.until[k].copy(),
                                   "flags": brain.flags.copy()}
                    if hasattr(brain, "looked") and hasattr(brain, "counts") and "heading" in o:
                        at_death[k].update(looked=np.asarray(brain.looked[k]).copy(),
                                           counts=np.asarray(brain.counts[k]).copy(),
                                           heading=float(np.asarray(o["heading"])[k]))
        command = super().__call__(o)
        if brain is not None and hasattr(brain, "known"):
            times = known_at.setdefault("times", np.full(brain.known.shape, np.inf))
            times[brain.known & np.isinf(times)] = float(o["time"])
            if hasattr(brain, "counts") and "tags" in o["truth"]:
                floor_held(o, np.asarray(brain.counts), times)
        return command


def floor_held(o, counts, times):
    """known_at's floor and missed after decision o, from the brain's looked counts and its memory's first times."""
    time, truth = float(o["time"]), o["truth"]
    if "floor" not in known_at:
        tags, normals = np.asarray(truth["tags"], float), np.asarray(truth["normals"], float)
        blocks = []
        for out in plate_sight.OUT:
            c, inside = plate_sight.cells(tags + out * normals)
            blocks.append(np.where(inside, (c // fast_reflex.GRID) // fast_reflex.BLOCK * fast_reflex.BLOCKS
                                   + (c % fast_reflex.GRID) // fast_reflex.BLOCK, -1))
        known_at.update(blocks=np.stack(blocks, -1), floor=np.full(tags.shape[:2], np.inf),
                        missed=np.zeros(tags.shape[:2]), state=np.zeros(tags.shape[:2], bool), last=time)
    blocks = known_at["blocks"]
    n, plates = blocks.shape[:2]
    looked = np.take_along_axis(counts, np.maximum(blocks, 0).reshape(n, -1), 1).reshape(blocks.shape)
    held = ((looked >= fast_reflex.UNLOOKED * fast_reflex.BLOCK ** 2) & (blocks >= 0)).all(axis=2)
    floor = known_at["floor"]
    floor[held & np.isinf(floor)] = time
    known_at["missed"] += (time - known_at["last"]) * known_at["state"]
    slots = np.minimum(np.arange(plates), times.shape[1] - 1)
    alive = np.asarray(o.get("alive", np.ones(n, bool)), bool).reshape(n, 1)
    known_at.update(state=held & alive & (np.asarray(truth["gone"]) <= 0) & np.isinf(times[:, slots]), last=time)


def mourned(make):
    def made(*args, **kwargs):
        map_diag.seen["agent"] = make(*args, **kwargs)
        return Mourner(map_diag.seen["agent"])

    return made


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
    oracle.ways_from(free, dist, int(i0), int(j0))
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


def aim(snap, docks, pad, half, centres, radii, lit, pos, woke=None):
    """What it was making for as it died (snap: its brain then, see Mourner), true position pos, the plates lit
    then: the plate (its index in docks) its memory held lit nearest in a straight line from where its brain held it
    stood, as fast_reflex.step picks it, whether that plate was lit, the straight distance to it, its true way from
    pos, the robot's own way to it over its map then (fast_reflex.path with its way's wall cost, margin and unknown
    cost) and how many of that way's cells its map held as obstacles, and the straight distance to it from woke, the
    true position where it last woke (the walk it set out on, which --lit-afford prices); and the plate lit then
    nearest by the true way. No goal ("-") if its memory held none lit."""
    ways = way_lengths(half, centres, radii, pos, docks, pad)
    near = np.where(lit, ways, np.inf)
    best = int(near.argmin()) if np.isfinite(near).any() else -1
    row = {"goal": "-", "goal_lit": "-", "best": str(best) if best >= 0 else "-", "best_way": near.min()}
    held = snap["known"] & (snap["until"] <= snap["time"])
    if held.any():
        px, py = snap["pos"]
        straight = np.where(held, np.hypot(snap["food"][:, 0] - px, snap["food"][:, 1] - py), np.inf)
        k = int(straight.argmin())
        tx, ty = snap["food"][k, :2]
        q = int(np.linalg.norm(docks - snap["food"][k, :2], axis=1).argmin())
        flags = snap["flags"]
        length, _, crossed = fast_reflex.path(snap["grid"], px, py, tx, ty, float(flags[6]), int(flags[9]),
                                              float(flags[10]), len(flags) > 54 and flags[54] == 1)
        row.update(goal=str(q), goal_lit="yes" if lit[q] else "no", goal_straight=straight[k], goal_way=ways[q],
                   own_way=length, crossed=int(crossed))
        if woke is not None:
            row["goal_from_wake"] = float(np.linalg.norm(docks[q] - woke))
    return row


def frontier_left(snap):
    """What its frontier senses held as it died (snap: its brain then, see Mourner; a fast_reflex brain with
    --frontier-reach): the straight distance (m) from where its brain held it stood to the frontier cell
    fast_reflex.reach finds there as its flags have it (frontier; inf: none, so the frontier's senses were quiet, as
    when the teacher lies down for having nothing left to find), and to the one it finds with the way going on from
    cells the map does not hold free too (frontier_loose; it differs only with --frontier-free; with
    --frontier-fallback, frontier is frontier_loose once none is found over the free floor). Inf in both: every cell
    not looked at lies behind the map's walls; in frontier alone: behind floor the map does not hold free. Viewpoints
    (--frontier-face) are left out. Empty for a brain without them."""
    if "looked" not in snap or snap["flags"][16] < 1:
        return {}
    flags, (px, py) = snap["flags"], snap["pos"]
    border = len(flags) > 35 and flags[35] == 1
    found = {}
    for name, free in (("frontier", flags[16] >= 2), ("frontier_loose", False)):
        found[name] = fast_reflex.reach(snap["grid"], snap["looked"], snap["counts"], px, py, snap["heading"],
                                        flags[12] / 1000.0, int(flags[9]), float(flags[10]), bool(free),
                                        border=bool(border))
    if found["frontier"] < 0 and flags[16] == 3:
        found["frontier"] = found["frontier_loose"]
    row = {}
    for name, k in found.items():
        i, j = k // fast_reflex.GRID, k % fast_reflex.GRID
        row[name] = np.inf if k < 0 else float(np.hypot((i + 0.5) * fast_reflex.CELL - fast_reflex.EXTENT - px,
                                                        (j + 0.5) * fast_reflex.CELL - fast_reflex.EXTENT - py))
    return row


def sight(t, tags, normals, centres, radii, wake, end):
    """At its decisions from its last wake (wake) to its death (end): the seconds a plate lit then had its tag in the
    camera's sight as forage2d.camera takes it (within FIELD, REACH and SLANT off its face, not behind a post; its
    random misses aside), those plates, and the seconds its camera saw a tag (the track's seen). A lit plate in sight
    yet never seen points at the misses; none in sight, at where it looked (experiment 147). Against the track of
    flat 5's 128 arenas over 420 s awake: the camera saw a tag at 88 % of the decisions with one in sight (it misses
    10 %), at 0.06 % of the rest."""
    every = round(world2d.DECIDE / forage2d.DT)
    s = np.arange(-(-wake // every) * every, end, every)
    if not len(s):
        return 0.0, "-", 0.0
    h = t["heading"][s]
    if "pan" in t:  # the camera turned off the body's heading (forage2d.PAN_LIMIT)
        h = h + t["pan"][s]
    eye = t["pos"][s] + forage2d.CAMERA_X * np.stack([np.cos(h), np.sin(h)], -1)
    v = tags[None] - eye[:, None]
    distance = np.linalg.norm(v, axis=2)
    bearing = (np.arctan2(v[..., 1], v[..., 0]) - h[:, None] + math.pi) % (2 * math.pi) - math.pi
    facing = -np.einsum("sfk,fk->sf", v, normals) / np.maximum(distance, 1e-9)
    ok = ((np.abs(bearing) < forage2d.FIELD) & (distance < forage2d.REACH) & (facing > math.cos(forage2d.SLANT)) &
          (t["gone"][s] <= 0))
    real = radii > 0
    c, r = centres[real], radii[real]
    for i, f in zip(*np.nonzero(ok)):
        tt = np.clip((c - eye[i]) @ v[i, f] / max(v[i, f] @ v[i, f], 1e-9), 0, 1)
        if (np.linalg.norm(eye[i] + tt[:, None] * v[i, f] - c, axis=1) < r).any():
            ok[i, f] = False
    plates = ",".join(map(str, np.flatnonzero(ok.any(axis=0)))) or "-"
    return ok.any(axis=1).sum() * world2d.DECIDE, plates, (t["seen"][s] > 0).sum() * world2d.DECIDE


def clear(eye, v, centres, radii):
    """Whether each line of sight from eye along v (to its tag) passes no post (as forage2d.camera)."""
    free = np.ones(len(eye), bool)
    for at in range(0, len(eye), 1024):
        e, w = eye[at:at + 1024], v[at:at + 1024]
        tt = np.clip(np.einsum("mpk,mk->mp", centres[None] - e[:, None], w) / np.maximum((w * w).sum(1), 1e-9)[:, None],
                     0, 1)
        free[at:at + 1024] = ~(np.linalg.norm(e[:, None] + tt[..., None] * w[:, None] - centres, axis=2)
                               < radii).any(axis=1)
    return free


def placed(t, tags, normals, centres, radii, until):
    """Each plate's tag as the robot passed it by (experiment 189), at its decisions awake with the plate lit, from the
    start to until (s, a plate each: when its memory first knew the plate, its death or the end): the seconds its
    camera, turned to the tag where the robot stood, would have had the tag within REACH and SLANT off its face and not
    behind a post (sight's test without the field), the first such decision (s; inf: never), and the seconds the tag
    was in the camera's sight as the robot was heading (sight's test as it is). A tag never read yet placed was a turn
    away."""
    every = round(world2d.DECIDE / forage2d.DT)
    s = np.arange(0, len(t["pos"]), every)
    time, pos, h = s * forage2d.DT, t["pos"][s], t["heading"][s]
    if "pan" in t:  # the camera turned off the body's heading (forage2d.PAN_LIMIT)
        h = h + t["pan"][s]
    can = (t["gone"][s] <= 0) & ~t["asleep"][s].astype(bool)[:, None] & (time[:, None] < until[None])
    toward = tags[None] - pos[:, None]
    toward /= np.maximum(np.linalg.norm(toward, axis=2), 1e-9)[..., None]
    head = np.stack([np.cos(h), np.sin(h)], -1)
    real = radii > 0
    out = np.zeros((3, len(tags)))
    for f, (tag, normal) in enumerate(zip(tags, normals)):
        # Only a post within REACH and its radius of the tag can stand on a line of sight to it.
        near = real & (np.linalg.norm(centres - tag, axis=1) < forage2d.REACH + radii)
        counted = []
        for eye in (pos + forage2d.CAMERA_X * toward[:, f], pos + forage2d.CAMERA_X * head):
            v = tag - eye
            distance = np.linalg.norm(v, axis=1)
            ok = can[:, f] & (distance < forage2d.REACH) & (-v @ normal / np.maximum(distance, 1e-9)
                                                             > math.cos(forage2d.SLANT))
            if len(counted):
                bearing = (np.arctan2(v[:, 1], v[:, 0]) - h + math.pi) % (2 * math.pi) - math.pi
                ok &= np.abs(bearing) < forage2d.FIELD
            i = np.flatnonzero(ok)
            ok[i] = clear(eye[i], v[i], centres[near], radii[near])
            counted.append(ok)
        out[:, f] = (counted[0].sum() * world2d.DECIDE, time[counted[0]][0] if counted[0].any() else np.inf,
                     counted[1].sum() * world2d.DECIDE)
    return out


def lifelong(t):
    """An arena's meals and metres walked over its whole life, to its death or the end (forage2d's light track of
    it): with LIFE_STATS, where a brain gathers less energy than another and neither dies (experiment 170's flat 7)."""
    alive = t["battery"] > 0
    end = len(alive) if alive.all() else int(np.argmin(alive))
    return {"meals": int(t["ate"][:end].sum()),
            "walked_life": float(np.linalg.norm(np.diff(t["pos"][:end], axis=0), axis=1).sum())}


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
    under = np.linalg.norm(docks - pos[wake], axis=1)
    w = int(under.argmin())
    died_asleep = bool(asleep[end - 1])
    row = {"class": classify(died_asleep, lit, ways, reach, share), "meals": len(meals),
           "last_meal": meals[-1] * forage2d.DT if len(meals) else -1.0, "wake": wake * forage2d.DT,
           "battery": battery[wake], "reach": reach, "lit": ",".join(map(str, np.flatnonzero(lit))) or "-",
           "way": ways[lit].min(initial=np.inf), "walked": np.linalg.norm(np.diff(pos[wake:end], axis=0), axis=1).sum(),
           "touching": touched[wake:end].sum() * forage2d.DT, "blows": int(blows_of(t)[wake:end].sum()),
           "stuck_share": share, "nearest_lit": near, "slept_at": -1.0, "slept_plate": np.nan, "slept_lit": "-",
           "woke_plate": under[w], "woke_lit": "yes" if gone[wake, w] <= 0 else "no"}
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
    planner2d.make_oracle = mourned(planner2d.make_oracle)
    planner2d.make_reflex = mourned(planner2d.make_reflex)
    first = planner2d.EPISODE_BASE + args.first
    seeds = list(range(first, first + args.episodes)) if args.episodes else planner2d.TEST_SEEDS
    rows = []
    plate_rows = []
    for robust in (False, True):
        world = "robust" if robust else "nominal"
        for start in range(0, len(seeds), planner2d.SCORE_BATCH):
            batch = seeds[start:start + planner2d.SCORE_BATCH]
            map_diag.seen.clear()
            at_death.clear()
            known_at.clear()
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
                       "lived": (t["battery"] > 0).sum() * forage2d.DT, "class": "lives", **lifelong(t),
                       **{key: float(np.ravel(stats[key])[k]) for key in LIFE_STATS + STORE if key in stats}}
                times = known_at.get("times")
                floor, missed = known_at.get("floor"), known_at.get("missed")
                slots = np.minimum(np.arange(len(docks)), fast_reflex.TAG_LIMIT - 1)
                knew = np.full(len(docks), np.inf) if times is None else times[k, slots]
                alive = t["battery"] > 0
                until = np.minimum(knew, (len(alive) if alive.all() else int(np.argmin(alive))) * forage2d.DT)
                passed = placed(t, np.asarray(truth["tags"])[k], np.asarray(truth["normals"])[k], centres, radii,
                                until)
                for p, way in enumerate(way_lengths(half, centres, radii, t["pos"][0], docks, pad)):
                    plate_rows.append({"world": world, "seed": seed, "plate": p, "way": way, "known_at": knew[p],
                                       "floor_at": np.inf if floor is None else floor[k, p],
                                       "missed": np.nan if missed is None else missed[k, p],
                                       **dict(zip(("placed", "placed_at", "faced"), passed[:, p]))})
                got = death(t, docks, pad, half, centres, radii, args.life)
                if got is not None:
                    more, wake, end = got
                    row.update(more)
                    looked, plates, saw = sight(t, np.asarray(truth["tags"])[k], np.asarray(truth["normals"])[k],
                                                centres, radii, wake, end)
                    row.update(in_sight=looked, in_sight_plates=plates, saw=saw)
                    snap = at_death.get(k)
                    if snap is not None:
                        row.update(aim(snap, docks, pad, half, centres, radii, t["gone"][end - 1] <= 0,
                                       t["pos"][end - 1], t["pos"][wake]))
                        row.update(frontier_left(snap))
                        if "looked" in snap:
                            np.savez_compressed(os.path.join(out, f"{world}-{seed}.npz"),
                                                grid=snap["grid"].astype(np.float32),
                                                looked=snap["looked"].astype(np.float32),
                                                counts=snap["counts"].astype(np.float32), pos=snap["pos"],
                                                heading=snap["heading"], flags=snap["flags"], time=snap["time"],
                                                centres=centres[radii > 0], radii=radii[radii > 0], docks=docks,
                                                gone=t["gone"][end - 1])
                    real = radii > 0
                    grid = snap["grid"] if snap is not None else brain.grid[k] if brain is not None else None
                    cells = map_diag.cells_of(grid) if grid is not None else np.zeros((0, 2))
                    map_diag.draw(os.path.join(out, f"{world}-{seed}.png"), t["pos"][wake:end], t["touched"][wake:end],
                                  centres[real], radii[real], cells, docks, pad, t["gone"][end - 1])
                    print(f"{world} {seed}: {row['class']}, dead at {row['lived']:.0f} s; {row['meals']} meals, the last at "
                          f"{row['last_meal']:.0f} s; woke at {row['wake']:.0f} s with {row['battery']:.2f} (reach "
                          f"{row['reach']:.0f} m), {row['woke_plate']:.2f} m from a plate "
                          f"{'lit' if row['woke_lit'] == 'yes' else 'dark'} then, plates lit {row['lit']} (the nearest "
                          f"by the way {row['way']:.1f} m); "
                          f"walked {row['walked']:.1f} m, touching {row['touching']:.0f} s, {row['blows']} blows, "
                          f"{row['stuck_share']:.0%} of its last {STUCK_SPAN:.0f} s; came within "
                          f"{row['nearest_lit']:.2f} m of a lit plate; a lit plate's tag in sight "
                          f"{row['in_sight']:.0f} s (plates {row['in_sight_plates']}), a tag seen {row['saw']:.0f} s" + (
                              f"; asleep from {row['slept_at']:.0f} s, {row['slept_plate']:.2f} m from a plate "
                              f"{'lit' if row['slept_lit'] == 'yes' else 'dark'} then" if row["class"] == "asleep" else "")
                          + (f"; making for plate {row['goal']} ({'lit' if row['goal_lit'] == 'yes' else 'dark'}), "
                             f"{row['goal_straight']:.1f} m straight ({row['goal_from_wake']:.1f} m from where it "
                             f"woke), {row['goal_way']:.1f} m by the true way, its own "
                             f"way {row['own_way']:.1f} m crossing {row['crossed']} cells its map held as obstacles"
                             if row.get("goal", "-") != "-" else "; making for no plate")
                          + (f"; the nearest lit by the true way: plate {row['best']}, {row['best_way']:.1f} m"
                             if "best" in row and row["best"] != "-" else "")
                          + (f"; its frontier {row['frontier']:.1f} m off ({row['frontier_loose']:.1f} m over floor "
                             f"not held free)" if "frontier" in row else ""), flush=True)
                rows.append(row)
            # t's arrays are views of the track's: kept, this world's track would stay in memory through the next.
            del track, t
    with open(os.path.join(out, "deaths.tsv"), "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            f.write("\t".join(v if isinstance(v, str) else str(v) if isinstance(v, int) else f"{v:.6g}"
                              for v in (row.get(c, "") for c in COLUMNS)) + "\n")
    with open(os.path.join(out, "plates.tsv"), "w") as f:
        f.write("\t".join(PLATE_COLUMNS) + "\n")
        for row in plate_rows:
            f.write("\t".join(v if isinstance(v, str) else str(v) if isinstance(v, int) else f"{v:.6g}"
                              for v in (row[c] for c in PLATE_COLUMNS)) + "\n")
    for world in ("nominal", "robust"):
        mine = [r for r in rows if r["world"] == world]
        dead = [r for r in mine if r["class"] != "lives"]
        print(f"{world}: {len(dead)} of {len(mine)} die: " + ", ".join(
            f"{c} {sum(r['class'] == c for r in dead)}" for c in CLASSES))


if __name__ == "__main__":
    out = sys.argv.pop(1)
    planner2d.score = lambda args: deaths(args, out)
    sys.argv[1:1] = ["score"]
    planner2d.main()
