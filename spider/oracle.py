"""A teacher that knows the world (experiment 50): where every charging plate, wall and post is, which tags are there.
It goes the shortest way that keeps CLEAR from everything to the nearest plate there is, and stays on it with commands
under the dock's still, correcting the gait's drift. What no brain can do (it sees only its sensors); what it scores is
the ceiling of the world, and its moves are what a student (spider.distil) can copy."""
import heapq
import math
import os

import numpy as np
from numba import njit, prange

from spider import forage2d, world2d

# Keeps this far between its centre and anything (m): the body (RADIUS), touching's margin and a little more.
CLEAR = world2d.RADIUS + 0.06 + 0.05
GRID = 0.05
# Cells too near something cost PENALTY times as much, cells where the body would be inside something BLOCKED (not
# forbidden: a robot inside one must still get out).
PENALTY = 20.0
BLOCKED = 1000.0
# How far (cells) it looks for a cell it can stand on when its own counts as inside something.
SNAP = 3
# How far along the way it aims (cells), and how near its spot on the plate it holds (a share of the pad's radius).
AHEAD = 6
HOLD = 0.3
# How far from the plate's centre it counts as on it, lying down (a share of the pad's radius), and how much further (m)
# a plate counts where it cannot stand without touching.
ON = 0.8
UNCLEAR = 10.0
# A spot with this much more room (m) if the plate has one: holding, the gait's drift moves it a few cm.
SPARE = 0.04
# Nearer than this (m, straight) it slides onto the plate; turning more than this (rad) it does not walk on.
NEAR = 0.4
# Not moving 3 cm in STUCK decisions while walking: it backs off for BACK decisions.
STUCK = 5
BACK = 2
TURN_FIRST = 0.6
# Room (m) beyond which a place to wait is no better.
ROOMY = 0.8
# Exploring (seen_only): blocks this wide (m), reached within REACHED (m), where it turns round for SPIN decisions.
BLOCK = 0.5
REACHED = 0.3
SPIN = 12
# Exploring, its way keeps this much more room (m): no hurry, and a post's touching costs more than a longer way.
EXPLORE_ROOM = 0.05
# The walls' stretches it keeps track of having looked at (m).
SEGMENT = 0.25
# Where it turns round it needs this much more room (m): turning on the spot it drifts about 10 cm.
LOOK_ROOM = 0.12
# With sleep: on a plate it lies down below LOW of the battery and gets up at HIGH (scripted sleepers, experiment 64:
# sleeping low and charging full scores near the best; the margin keeps it alive if the walk there takes longer).
LOW = 0.1
HIGH = 0.95
# Knowing only what it has felt (knows 'camera' or 'sonar', experiment 78): a post counts as felt when an echo or a
# camera's range ends within FELT (m, plus FELT_SHARE of the range) of its surface, or it bumped within BUMP (m) of it;
# its map takes in what it felt at most every UPDATE decisions (each new map costs its ways anew), at once on a bump; exploring, every
# UNSEEN_AREA (m^2) not yet in its sensors' sight within LOOK (m) of a spot counts as one of the walls' stretches.
FELT = 0.05
FELT_SHARE = 0.05
BUMP = world2d.RADIUS + 0.08
UPDATE = 10
UNSEEN_AREA = 0.25
# Its ways go UNSEEN_COST times as costly through cells its sensors have not swept (a wall beside its way the sonar
# never saw would be touched); what it has swept its ways take in with its map, and at least every SWEPT decisions.
UNSEEN_COST = 3.0
SWEPT = 30
LOOK = 1.5
# The explorer (explore_above, issue 40): it explores with the battery above EXPLORE_ABOVE of full, and below it goes
# to a plate and sleeps there (not waiting for LOW); it starts again only once charged (getting up, or at HIGH: charging
# awake, it would leave at once). A wall's point it looked at more than STALE s ago counts as not looked at; a known
# tag in its camera's view (by its map) not seen for MISSES decisions it forgets (that charger has gone dark;
# harvesting, it counts it dark). Its control (roam False, "settled") does all that but explores only when it knows no
# plate it can reach, as the oracle.
EXPLORE_ABOVE = 0.6
STALE = 600.0
MISSES = 3

_gaps = {}
# A grid's 8 neighbours and the way's length (m) to each.
MOVES = np.array([(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj], np.int64)
LENGTHS = np.array([GRID * math.hypot(di, dj) for di, dj in MOVES.tolist()])


@njit(cache=True, parallel=True)
def gaps_grid(xs, half, centres, radii):
    """Each cell's room (m) on the grid xs by xs: the least of half less its larger coordinate (the walls) and its
    distance to each post less the post's radius. A post is measured only where it could come nearer than the room
    found so far (the skip's margin is far above rounding, so the result is numpy's to the last bit)."""
    size = len(xs)
    gap = np.empty((size, size))
    for i in prange(size):
        for j in range(size):
            g = half - max(abs(xs[i]), abs(xs[j]))
            for p in range(len(radii)):
                r = radii[p]
                if r <= 0 or g + r <= 0:
                    continue
                dx, dy = xs[i] - centres[p, 0], xs[j] - centres[p, 1]
                if dx * dx + dy * dy > (g + r) * (g + r) * (1.0 + 1e-9):
                    continue
                d = math.hypot(dx, dy) - r
                if d < g:
                    g = d
            gap[i, j] = g
    return gap


@njit(cache=True)
def ways_from(free, dist, i0, j0):
    """Dijkstra's shortest ways (m) over the grid's free cells from cell (i0, j0), whose dist holds where it starts
    (inf elsewhere), to its 8 neighbours (MOVES, LENGTHS): fills dist."""
    size = free.shape[0]
    heap = [(dist[i0, j0], i0, j0)]
    while len(heap):
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for k in range(len(LENGTHS)):
            a, b = i + MOVES[k, 0], j + MOVES[k, 1]
            if 0 <= a < size and 0 <= b < size and free[a, b] and d + LENGTHS[k] < dist[a, b]:
                dist[a, b] = d + LENGTHS[k]
                heapq.heappush(heap, (d + LENGTHS[k], a, b))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Oracle:
    def __init__(self, copies=1, seen_only=False, sleep=False, knows="all", explore_above=None, roam=True, model=None,
                 harvest=False, camp=False, cone=False):
        """seen_only: a fairer teacher (experiment 52) that knows the walls and posts but goes only to the tags its
        camera has seen (and those forage2d.run's known gives it from the start: a resident, experiment 90), forgets
        one it finds gone when it gets there (harvesting: see below), and else explores (see explore). sleep: the
        world charges only asleep (forage2d.run's sleep, experiment 65): it still goes to a plate and holds there, and
        on it sleeps below LOW of the battery until HIGH, or until its plate goes (a fourth command). knows: 'all' the
        walls and posts; 'sonar' (seen_only) only those it has felt (sonar's echoes, bumps), planning as if the rest were
        free and exploring also where its sensors have not been; 'camera' also by the camera as a range finder
        (forage2d's camera_walls; experiment 78); 'map' as 'sonar', but its walls and posts are the reflex brain's own
        map (an occupied cell a post), built by the brain's code (spider/fast_reflex.py's step, as a pupil obeying
        this oracle's commands) from the same senses, one decision late (experiment 87); it needs the body's model.
        explore_above (seen_only): an explorer that explores also when it
        knows a plate, while its battery is above that share of full (see EXPLORE_ABOVE); with roam False, its
        control: the same but exploring only when it knows no plate it can reach. harvest (with sleep; the score is
        the energy gained, issue 45): it lies down on a plate it gets to at once and sleeps there till the plate goes
        dark (the battery full, the rest goes to the offspring); knowing every plate (not seen_only) and none lit, it
        sleeps where it is till one lights up. Seen_only, it remembers since when a plate it found dark (getting there,
        or the explorer missing its tag) has been dark and counts it lit again once seen lit or dark so long it must
        have relit (forage2d's relit: so no trip is wasted, and no plate is full yet); with every plate it knows dark,
        it sleeps on the nearest (it charges when that plate lights up) and gets up when another counts lit (issue
        46). camp (with sleep): it lies down on the first plate it gets to and never gets up, charging whenever that
        plate is lit (issue 45's baseline). cone (knows 'map'): the brain's map takes the sonar by its cone
        (fast_reflex.cone, issue 48)."""
        self.copies, self.seen_only, self.sleep, self.knows = copies, seen_only or knows != "all", sleep, knows
        self.harvest, self.camp = harvest, camp
        self.felt, self.mapped, self.since_map, self.unseen, self.version = None, None, None, {}, None
        self.swept, self.since_swept = {}, None
        self.known, self.visited, self.goal, self.spin, self.looked = None, {}, {}, None, {}
        self.dark, self.waiting = None, None
        self.fields = {}
        self.trail, self.backing, self.since = None, None, None
        self.waits = {}
        self.reach = {}
        self.above, self.roaming, self.times, self.misses = explore_above, None, {}, None
        self.roam = roam
        self.model, self.brain, self.cone = model, None, cone
        if knows == "map" and model is None:
            raise ValueError("knowing the brain's map needs the body's model (the brain's map uses it)")
        if explore_above is not None and not self.seen_only:
            raise ValueError("the explorer goes only to the tags it has seen (seen_only)")

    def world(self, k, truth):
        """Robot k's walls and posts as it knows them: a post it has not felt has radius 0."""
        if self.knows == "all":
            return truth["centres"][k], truth["radii"][k]
        if self.knows == "map":
            from spider import fast_reflex
            i, j = np.divmod(np.flatnonzero(self.mapped[k]), fast_reflex.GRID)
            centres = np.stack([-fast_reflex.EXTENT + (i + 0.5) * fast_reflex.CELL,
                                -fast_reflex.EXTENT + (j + 0.5) * fast_reflex.CELL], axis=1)
            return centres, np.full(len(centres), fast_reflex.CELL / 2)
        return truth["centres"][k], np.where(self.mapped[k], truth["radii"][k], 0.0)

    def feel(self, s):
        """Takes in the posts its sensors hit now and the cells they swept (knows 'camera', 'sonar' or 'map')."""
        truth, pos, heading = s["truth"], s["pos"], s["heading"]
        n = len(pos)
        if self.felt is None:
            self.felt = np.zeros((n, self.brain.grid.shape[1]) if self.knows == "map" else truth["radii"].shape, bool)
            self.mapped, self.since_map, self.version = self.felt.copy(), np.zeros(n, int), np.zeros(n, int)
            self.since_swept = np.zeros(n, int)
        walls = s.get("walls") if self.knows == "camera" else None
        for k in range(n):
            if not s["alive"][k]:
                continue
            centres, radii = truth["centres"][k], truth["radii"][k]
            half = float(truth["half"][k])
            size = int(math.ceil(2 * half / GRID)) + 1
            if k not in self.unseen or self.unseen[k].shape[0] != size:
                self.unseen[k] = np.ones((size, size), bool)
            ends = []
            h = float(heading[k])
            o = pos[k] + world2d.SONAR_X * np.array([math.cos(h), math.sin(h)])
            r = float(s["reading"][k])
            if r < world2d.SONAR_MAX - 0.01:
                ends += [(o + r * np.array([math.cos(h + a), math.sin(h + a)]), FELT + FELT_SHARE * r)
                         for a in world2d.SONAR_RAYS]
            self.sweep(k, half, o, h, min(r, world2d.SONAR_MAX))
            if walls is not None:
                e = pos[k] + forage2d.CAMERA_X * np.array([math.cos(h), math.sin(h)])
                bound = forage2d.wall_bound(walls[k], s.get("walls_near", False))
                for q, a in enumerate(np.linspace(-forage2d.FIELD, forage2d.FIELD, walls.shape[1])):
                    d = float(walls[k, q])
                    if bound[q]:
                        continue
                    if d < forage2d.WALL_REACH - 0.01:
                        ends.append((e + d * np.array([math.cos(h + a), math.sin(h + a)]), FELT + FELT_SHARE * d))
                    self.sweep(k, half, e, h + a, d)
            if self.knows == "map":
                from spider.planner2d import OBSTACLE
                self.felt[k] = self.brain.grid[k] > OBSTACLE
            else:
                surface = np.hypot(*(centres - pos[k]).T) - radii
                if s["bumped"][k]:
                    self.felt[k] |= (radii > 0) & (surface < BUMP)
                for end, tolerance in ends:
                    self.felt[k] |= (radii > 0) & (np.abs(np.hypot(*(centres - end).T) - radii) < tolerance)
            self.since_map[k] += 1
            self.since_swept[k] += 1
            if (self.since_map[k] >= UPDATE or s["bumped"][k]) and (self.felt[k] != self.mapped[k]).any() \
                    or self.since_swept[k] >= SWEPT or k not in self.swept:
                self.mapped[k], self.since_map[k], self.since_swept[k] = self.felt[k], 0, 0
                self.swept[k] = ~self.unseen[k]
                self.version[k] += 1
        if len(self.fields) > 256:
            self.fields.clear()

    def sweep(self, k, half, origin, angle, length):
        """Marks the cells along a sensor's ray (and where it stands) as in its sight."""
        size = self.unseen[k].shape[0]
        t = np.arange(0.0, length, GRID / 2)
        points = np.concatenate([origin + t[:, None] * np.array([math.cos(angle), math.sin(angle)]), origin[None]])
        cells = np.clip(np.round((points + half) / GRID).astype(int), 0, size - 1)
        self.unseen[k][cells[:, 0], cells[:, 1]] = False

    @staticmethod
    def gaps(half, centres, radii):
        """The grid's size and every cell's room (m) to the nearest wall or post (kept: gaps_grid takes a flat's
        thousand posts in 15 ms, numpy took 0.3-0.8 s)."""
        key = (round(float(half), 3), np.asarray(centres).tobytes(), np.asarray(radii).tobytes())
        if key not in _gaps:
            if len(_gaps) > 64:
                _gaps.clear()
            _gaps[key] = Oracle._gaps(half, centres, radii)
        return _gaps[key]

    @staticmethod
    def _gaps(half, centres, radii):
        size = int(math.ceil(2 * half / GRID)) + 1
        xs = -half + GRID * np.arange(size)
        centres = np.ascontiguousarray(np.asarray(centres, float).reshape(-1, 2))
        return size, gaps_grid(xs, float(half), centres, np.ascontiguousarray(np.asarray(radii, float).reshape(-1)))

    def refuge(self, half, centres, radii, pos):
        """Where it waits when no plate can be reached: the roomiest point it can reach (drift would take it into a
        wall if it stood anywhere)."""
        size, gap = self.gaps(half, centres, radii)
        dist, _, _ = self.field(half, centres, radii, pos)
        score = np.minimum(gap, ROOMY) - 0.01 * dist
        score[dist >= self.FAR] = -np.inf
        i, j = np.unravel_index(np.argmax(score), score.shape)
        return np.array([-half + GRID * i, -half + GRID * j])

    # A way this long (m) or more goes through something, and to a plate it gives that plate up.
    FAR = BLOCKED * GRID
    GIVE_UP = FAR
    # Seen_only, the decisions it spends at the start looking round (explore's spin) before it sets off.
    LOOK_FIRST = 0

    @staticmethod
    def costs(gap, clear):
        """A cell's cost a metre by its room (m): near something PENALTY, where the body would be inside it BLOCKED."""
        return np.where(gap >= clear, 1.0, np.where(gap >= world2d.RADIUS, PENALTY, BLOCKED))

    def back_off(self, k, truth, pos, heading):
        """The command while backing off (stuck): back and turn."""
        return (0.5, -1.0, 0.0)

    def field(self, half, centres, radii, target, clear=CLEAR, k=None):
        """The way's length (m) from every cell to target over a grid of the arena, cells near something PENALTY
        times as costly; with robot k knowing only what it felt, those its sensors have not swept UNSEEN_COST times."""
        swept = self.swept.get(k) if k is not None and self.knows != "all" else None
        key = (clear, round(float(half), 3), tuple(np.round(target, 3)), np.round(radii, 3).tobytes(),
               np.round(centres, 3).tobytes()) + (() if swept is None else (k, int(self.version[k])))
        if key in self.fields:
            return self.fields[key]
        size, gap = self.gaps(half, centres, radii)
        cost = self.costs(gap, clear)
        if swept is not None and swept.shape == cost.shape:
            cost = np.where(~swept & (cost < BLOCKED), cost * UNSEEN_COST, cost)
        goal = (min(max(int(round((target[0] + half) / GRID)), 0), size - 1),
                min(max(int(round((target[1] + half) / GRID)), 0), size - 1))
        dist = np.full((size, size), np.inf)
        dist[goal] = 0.0
        heap = [(0.0, goal)]
        steps = [(di, dj, GRID * math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if d > dist[i, j]:
                continue
            for di, dj, length in steps:
                a, b = i + di, j + dj
                if 0 <= a < size and 0 <= b < size:
                    nd = d + length * 0.5 * (cost[i, j] + cost[a, b])
                    if nd < dist[a, b]:
                        dist[a, b] = nd
                        heapq.heappush(heap, (nd, (a, b)))
        self.fields[key] = (dist, size, cost >= BLOCKED)
        return self.fields[key]

    @staticmethod
    def spot(half, centres, radii, dock, pad):
        """The point of the plate (within ON - HOLD of its radius: held within HOLD of it, it is on the plate) nearest
        its centre that keeps CLEAR from everything, and whether there is one (else the clearest). Searched up to ON, it
        could hold just beyond ON, awake by a lit plate till its battery ran out (experiment 94)."""
        rings = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in np.linspace(0.02, (ON - HOLD) * pad, 6)
                                 for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
        points = dock + np.array(rings)
        gap = half - np.abs(points).max(axis=1)
        for c, r in zip(centres, radii):
            if r > 0:
                gap = np.minimum(gap, np.hypot(*(points - c).T) - r)
        for need in (CLEAR + SPARE, CLEAR):
            ok = gap >= need
            if ok.any():
                return points[np.argmax(ok)], True
        return points[np.argmax(gap)], False

    def __call__(self, s):
        if self.knows == "map" and self.brain is None:
            from spider import planner2d
            from spider.fast_reflex import FastReflex
            n = len(s["pos"])
            self.brain = FastReflex(self.model, np.zeros((n, planner2d.reflex_size())), 1, 0.0, rules=np.zeros((n, 0)),
                                    cone=self.cone)
        command = self.decide(s)
        if self.brain is not None:
            # The brain's map takes in what it senses now, and expects this command to do what the body's model says.
            self.brain.taught[:, :3] = command[:, :3]
            self.brain(s)
        return command

    def decide(self, s):
        command = self.walk(s)
        if not self.sleep:
            return command
        truth = s["truth"]
        lit = truth["gone"] <= 0
        # On a plate it can charge at: one there, and (seen_only) known; the camper's own plate even while dark.
        dist = np.linalg.norm(s["pos"][:, None] - truth["dock"], axis=2)
        d = dist if self.camp else np.where(lit, dist, np.inf)
        if self.seen_only:
            d = np.where(self.known, d, np.inf)
        on = d.min(axis=1) < ON * truth["pad"]
        battery, asleep = np.asarray(s["battery"]), np.asarray(s["asleep"]) > 0
        if self.camp:
            wish = on
        elif self.harvest and self.seen_only:
            # Every plate it knows dark: it sleeps on the one it has walked to, charging when that one lights up.
            wish = on | self.waiting & (np.where(self.known, dist, np.inf).min(axis=1) < ON * truth["pad"])
        elif self.harvest:
            wish = on | ~lit.any(axis=1)
        else:
            # The explorer lies down at once: what it would spend standing there it spends exploring.
            wish = on & np.where(asleep, battery < HIGH, battery < (LOW if self.above is None else self.above))
        command[wish] = 0.0
        return np.concatenate([command, np.where(wish, 1.0, -1.0)[:, None]], axis=1)

    def walk(self, s):
        truth = s["truth"]
        pos, heading = s["pos"], s["heading"]
        command = np.zeros((len(pos), 3))
        pad, still = truth["pad"], truth["still"]
        if self.trail is None:
            self.trail, self.backing, self.since = [], np.zeros(len(pos), int), np.zeros(len(pos), int)
        self.trail = (self.trail + [pos.copy()])[-STUCK:]
        # Lying still is not being stuck: getting up, it would back off at once (into the wall behind its mat).
        self.since = np.where(np.asarray(s.get("asleep", np.zeros(len(pos)))) > 0, 0, self.since + 1)
        stuck = (self.since >= STUCK) & (np.linalg.norm(self.trail[-1] - self.trail[0], axis=1) < 0.03)
        now = float(s.get("time", 0.0))
        if self.knows != "all":
            self.feel(s)
        if self.seen_only and self.known is None:
            # The tags it knows: those seen, and those it knew from the start (forage2d.run's known); harvesting, since
            # when it has found each dark (-inf: lit as far as it knows), and whether it waits for one to light up.
            self.known = np.array(s["known"], bool) if "known" in s else np.zeros(truth["gone"].shape, bool)
            self.dark, self.waiting = np.full(self.known.shape, -np.inf), np.zeros(len(pos), bool)
            self.spin = np.full(len(pos), self.LOOK_FIRST, int)
        if self.above is not None and self.roaming is None:
            self.roaming, self.misses = np.asarray(s["battery"]) >= self.above, np.zeros(truth["gone"].shape, int)
            self.lying = np.zeros(len(pos), bool)
        for k in range(len(pos)):
            if not s["alive"][k]:
                continue
            if self.seen_only and s["which"][k] >= 0:
                self.known[k, s["which"][k]] = True
                self.dark[k, s["which"][k]] = -np.inf
            if self.seen_only:
                self.look(k, float(truth["half"][k]), truth, pos[k], heading[k], now)
            if self.above is not None:
                self.unsee(k, truth, pos[k], heading[k], s["which"][k], now)
                battery = float(s["battery"][k])
                woke = self.lying[k] and not s["asleep"][k]
                self.lying[k] = s["asleep"][k] > 0
                self.roaming[k] = battery >= self.above and (self.roaming[k] or woke or battery >= HIGH)
            if self.backing[k] > 0:
                self.backing[k] -= 1
                command[k] = self.back_off(k, truth, pos[k], heading[k])
                continue
            half = float(truth["half"][k])
            if self.seen_only and self.harvest:
                # Got to a plate it knew and found it dark: it remembers since when; found lit, it is lit again.
                near = np.hypot(*(truth["dock"][k] - pos[k]).T) < NEAR
                gone = truth["gone"][k] > 0
                self.dark[k, near & gone & self.counted(k, truth, now)] = now
                self.dark[k, near & ~gone] = -np.inf
                # It goes to the plates lit as far as it knows; knowing none, it waits on the nearest it knows (decide),
                # unless the explorer roams.
                lit = self.known[k] & self.counted(k, truth, now)
                self.waiting[k] = self.known[k].any() and not lit.any() and not (
                    self.above is not None and self.roam and self.roaming[k])
                there = np.nonzero(lit if lit.any() else self.known[k])[0]
            elif self.seen_only:
                # Got to a plate it knew and its tag is gone: it forgets it.
                near = np.hypot(*(truth["dock"][k] - pos[k]).T) < NEAR
                self.known[k] &= ~(near & (truth["gone"][k] > 0))
                there = np.nonzero(self.known[k])[0]
            else:
                there = np.nonzero(truth["gone"][k] <= 0)[0]
            if len(there) == 0 or self.above is not None and self.roam and self.roaming[k]:
                if self.seen_only:
                    command[k] = self.explore(k, half, truth, pos[k], heading[k], stuck[k])
                continue
            best = None
            for f in there:
                target, clear = self.spot(half, *self.world(k, truth), truth["dock"][k, f], pad)
                dist, size, inside = self.field(half, *self.world(k, truth), target, k=k)
                i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos[k])
                if inside[i, j]:
                    # Pressed against something, its cell counts as inside it: the best cell it can stand on nearby.
                    i, j = min(((dist[a, b], a, b) for a in range(max(i - SNAP, 0), min(i + SNAP + 1, size))
                                for b in range(max(j - SNAP, 0), min(j + SNAP + 1, size)) if not inside[a, b]),
                               default=(0, i, j))[1:]
                # A plate it cannot stand on without touching only if there is no other.
                length = dist[i, j] + (0.0 if clear else UNCLEAR)
                if best is None or length < best[0]:
                    best = (length, target, dist, size, i, j, truth["normals"][k, f])
            length, target, dist, size, i, j, normal = best
            face = math.atan2(-normal[1], -normal[0])
            limit = 0.9 * still
            if length >= self.GIVE_UP and self.seen_only:
                command[k] = self.explore(k, half, truth, pos[k], heading[k], stuck[k])
                continue
            if length >= self.GIVE_UP:
                # Every way to a plate goes through something: no charging here, so it waits somewhere roomy.
                world = (k, float(half), truth["centres"][k].tobytes(), truth["radii"][k].tobytes())
                if world not in self.waits:
                    self.waits[world] = self.refuge(half, *self.world(k, truth), pos[k])
                target = self.waits[world]
                dist, size, _ = self.field(half, *self.world(k, truth), target, k=k)
                i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos[k])
                face, limit = heading[k], 1.0
            command[k] = self.steer(k, target, face, limit, dist, size, i, j, half, pos[k], heading[k], pad,
                                    stuck[k])
        return command

    @staticmethod
    def wall(half):
        """Points along the walls every SEGMENT m and their normals (into the room): where a tag may be."""
        xs = np.arange(-half + SEGMENT / 2, half, SEGMENT)
        one, zero = np.ones_like(xs), np.zeros_like(xs)
        points = np.concatenate([np.stack([xs, -half * one], 1), np.stack([xs, half * one], 1),
                                 np.stack([-half * one, xs], 1), np.stack([half * one, xs], 1)])
        normals = np.concatenate([np.stack([zero, one], 1), np.stack([zero, -one], 1), np.stack([one, zero], 1),
                                  np.stack([-one, zero], 1)])
        return points, normals

    @staticmethod
    def visible(at, points, normals, centres, radii):
        """Which of the wall's points (rows) the camera at each of at (columns) would see turned their way (near
        enough, not too slanted, no post in between), and their directions."""
        v = points[:, None, :] - at[None, :, :]
        distance = np.maximum(np.linalg.norm(v, axis=2), 1e-9)
        facing = -np.einsum("sak,sk->sa", v, normals) / distance
        ok = (distance < forage2d.REACH) & (facing > math.cos(forage2d.SLANT))
        for c, r in zip(centres, radii):
            if r > 0:
                t = np.clip(np.einsum("sak,sak->sa", c - at[None], v) / distance ** 2, 0, 1)
                closest = at[None] + t[..., None] * v
                ok &= np.linalg.norm(closest - c, axis=2) >= r
        return ok, np.arctan2(v[..., 1], v[..., 0])

    def surfaces(self, half, centres, radii, pos):
        """In a flat (spider/flat.py), where a tag may be: the walls' faces with a plate the robot can get to, one
        point every SEGMENT m, normals along the room's gradient (the flat's own list of places is not in the episode's
        truth; these are the same faces, give or take a few cm), and which cells it can get to."""
        size, gap = self.gaps(half, centres, radii)
        i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos)
        if gap[i, j] < world2d.RADIUS:
            # Pressed against a wall it has just felt, its cell is inside it: from the nearest cell with room.
            free = np.argwhere(gap >= CLEAR)
            if len(free):
                i, j = free[np.argmin(np.hypot(free[:, 0] - i, free[:, 1] - j))]
                pos = np.array([-half + GRID * i, -half + GRID * j])
        dist, _, _ = self.field(half, centres, radii, pos)
        reach = dist < self.FAR
        gx, gy = np.gradient(gap, GRID)
        xs = -half + GRID * np.arange(size)
        x, y = np.meshgrid(xs, xs, indexing="ij")
        skin = (gap > 0) & (gap <= GRID) & (half - np.maximum(np.abs(x), np.abs(y)) > 2 * GRID)
        i, j = np.nonzero(skin)
        keys = {}
        for a, b in zip(i, j):
            n = np.array([gx[a, b], gy[a, b]])
            if np.linalg.norm(n) < 0.5:
                continue
            n = n / np.linalg.norm(n)
            # Just off the wall's face: on it, its own posts would hide it from the camera.
            point = np.array([x[a, b], y[a, b]]) - (gap[a, b] - 0.02) * n
            # Its plate (as flat's, 0.42 m out) where the robot can get to.
            pa, pb = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in point + 0.42 * n)
            if not reach[pa, pb]:
                continue
            # One point per SEGMENT-wide block and facing (both faces of a wall are different places).
            key = (int((point[0] + half) // SEGMENT), int((point[1] + half) // SEGMENT),
                   int(round(math.atan2(n[1], n[0]) / (math.pi / 2))) % 4)
            keys.setdefault(key, (point, n))
        points = np.array([p for p, _ in keys.values()]).reshape(-1, 2)
        normals = np.array([n for _, n in keys.values()]).reshape(-1, 2)
        return points, normals, reach

    def unsee(self, k, truth, pos, heading, which, now=0.0):
        """The explorer forgets a known tag its camera should see now (by its map) but has not for MISSES decisions:
        that charger has gone dark (harvesting, it remembers since when instead)."""
        known = np.nonzero(self.known[k])[0]
        if len(known) == 0:
            return
        ok, direction = self.visible(pos[None], truth["tags"][k, known], truth["normals"][k, known],
                                     *self.world(k, truth))
        view = ok[:, 0] & (np.abs(np.vectorize(wrap, otypes=[float])(direction[:, 0] - heading)) < forage2d.FIELD)
        missed = view & (which < 0)
        self.misses[k, known] = np.where(missed, self.misses[k, known] + 1, 0)
        if self.harvest:
            self.dark[k, (self.misses[k] >= MISSES) & self.counted(k, truth, now)] = now
        else:
            self.known[k] &= self.misses[k] < MISSES

    def counted(self, k, truth, now):
        """Harvesting (seen_only), the plates robot k counts lit: not found dark since it last saw them lit, or found
        dark so long ago (forage2d's relit) that they must have relit since."""
        return now - self.dark[k] >= truth["relit"]

    def look(self, k, half, truth, pos, heading, now=0.0):
        """Marks the wall's points its camera sees now as looked at (the explorer: for STALE s)."""
        version = 0 if self.version is None else int(self.version[k])
        if k not in self.looked or self.looked[k][0] != (round(half, 3), version):
            if os.environ.get("SPIDER_FLAT"):
                points, normals, reach = self.surfaces(half, *self.world(k, truth), pos)
                self.reach[k] = reach
            else:
                points, normals = self.wall(half)
            looked, times = np.zeros(len(points), bool), np.full(len(points), -np.inf)
            if k in self.looked and self.looked[k][0][0] == round(half, 3) and len(points):
                # Its map grew: what it had looked at stays looked at.
                _, before, normals_before, looked_before = self.looked[k]
                was = {self.key(p, q, half) for p, q, l in zip(before, normals_before, looked_before) if l}
                looked = np.array([self.key(p, q, half) in was for p, q in zip(points, normals)], bool)
                if self.above is not None:
                    when = {self.key(p, q, half): t for p, q, t in zip(before, normals_before, self.times[k])}
                    times = np.array([when.get(self.key(p, q, half), -np.inf) for p, q in zip(points, normals)])
            self.looked[k] = ((round(half, 3), version), points, normals, looked)
            self.times[k] = times
        _, points, normals, looked = self.looked[k]
        ok, direction = self.visible(pos[None], points, normals, *self.world(k, truth))
        now_seen = ok[:, 0] & (np.abs(np.vectorize(wrap, otypes=[float])(direction[:, 0] - heading)) < forage2d.FIELD)
        looked |= now_seen
        if self.above is not None:
            self.times[k][now_seen] = now
            looked[:] = now - self.times[k] < STALE

    @staticmethod
    def key(point, normal, half):
        return (int((point[0] + half) // SEGMENT), int((point[1] + half) // SEGMENT),
                int(round(math.atan2(normal[1], normal[0]) / (math.pi / 2))) % 4)

    def unseen_near(self, k, half, spots):
        """How many UNSEEN_AREA its sensors have not swept within LOOK of each spot, among cells it can get to."""
        if self.knows == "all" or k not in self.unseen:
            return np.zeros(len(spots))
        unseen = self.unseen[k] & self.reach.get(k, np.ones_like(self.unseen[k]))
        size, w = unseen.shape[0], int(round(LOOK / GRID))
        table = np.zeros((size + 1, size + 1))
        table[1:, 1:] = unseen.cumsum(0).cumsum(1)
        i, j = (np.clip(np.round((spots[:, q] + half) / GRID).astype(int), 0, size - 1) for q in (0, 1))
        a0, a1 = np.maximum(i - w, 0), np.minimum(i + w + 1, size)
        b0, b1 = np.maximum(j - w, 0), np.minimum(j + w + 1, size)
        cells = table[a1, b1] - table[a0, b1] - table[a1, b0] + table[a0, b0]
        return np.floor(cells * GRID ** 2 / UNSEEN_AREA)

    def explore(self, k, half, truth, pos, heading, stuck):
        """Seen_only with no known plate it can reach (the explorer: also with charge to spare): on to the point with
        room that shows the most of the walls' stretches it has not looked at for the way there, turning to them there;
        once it has looked everywhere, all over again (the tags move)."""
        centres, radii = self.world(k, truth)
        _, points, normals, looked = self.looked[k]
        bad = self.visited.setdefault(k, set())
        if self.spin[k] > 0:
            ok, direction = self.visible(pos[None], points, normals, centres, radii)
            left = ok[:, 0] & ~looked
            self.spin[k] -= 1
            if left.any():
                turn = np.vectorize(wrap, otypes=[float])(direction[left, 0] - heading)
                return (float(np.sign(turn[np.argmin(np.abs(turn))])) or 1.0, 0.0, 0.0)
            self.spin[k] = 0
        for _ in range(3):
            goal = self.goal.get(k)
            if goal is not None:
                ok, _ = self.visible(goal[0][None], points, normals, centres, radii)
                if not (ok[:, 0] & ~looked).any() and not self.unseen_near(k, half, goal[0][None])[0]:
                    goal = self.goal[k] = None
            if goal is not None and np.hypot(*(goal[0] - pos)) < REACHED:
                self.goal[k] = None
                self.spin[k] = SPIN
                return self.explore(k, half, truth, pos, heading, stuck)
            if goal is None:
                size, gap = self.gaps(half, centres, radii)
                cells = int(round(BLOCK / GRID))
                spots, keys = [], []
                for bi in range(0, size, cells):
                    for bj in range(0, size, cells):
                        part = gap[bi:bi + cells, bj:bj + cells]
                        ci, cj = np.meshgrid(np.arange(part.shape[0]), np.arange(part.shape[1]), indexing="ij")
                        off = np.where(part >= CLEAR + LOOK_ROOM, np.hypot(ci - (cells - 1) / 2, cj - (cells - 1) / 2),
                                       np.inf)
                        a, b = np.unravel_index(np.argmin(off), off.shape)
                        if (bi, bj) not in bad and off[a, b] < np.inf and (
                                k not in self.reach or self.reach[k][bi + a, bj + b]):
                            spots.append((-half + GRID * (bi + a), -half + GRID * (bj + b)))
                            keys.append((bi, bj))
                if not spots:
                    return (0.0, 0.0, 0.0)
                spots = np.array(spots)
                ok, _ = self.visible(spots, points, normals, centres, radii)
                gain = (ok & ~looked[:, None]).sum(0) + self.unseen_near(k, half, spots)
                if gain.max() == 0:
                    looked[:] = False
                    if self.above is not None:
                        self.times[k][:] = -np.inf
                    continue
                value = gain / (np.hypot(*(spots - pos).T) + 1.0)
                best = int(np.argmax(value))
                goal = self.goal[k] = (spots[best], keys[best])
            dist, size, inside = self.field(half, centres, radii, goal[0], CLEAR + EXPLORE_ROOM, k)
            i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos)
            if inside[i, j]:
                i, j = min(((dist[a, b], a, b) for a in range(max(i - SNAP, 0), min(i + SNAP + 1, size))
                            for b in range(max(j - SNAP, 0), min(j + SNAP + 1, size)) if not inside[a, b]),
                           default=(0, i, j))[1:]
            if dist[i, j] >= self.FAR:
                bad.add(goal[1])
                self.goal[k] = None
                continue
            return self.steer(k, goal[0], heading, 1.0, dist, size, i, j, half, pos, heading, 1.0, stuck, hold=False)
        return (0.0, 0.0, 0.0)

    def steer(self, k, target, face, limit, dist, size, i, j, half, pos, heading, pad, stuck, hold=True):
        """The command that takes robot k along the field dist towards target and, with hold, holds it there facing
        face with every command under limit."""
        c, si = math.cos(heading), math.sin(heading)
        off = target - pos
        if hold and np.hypot(*off) < HOLD * pad:
            # On the plate: hold its centre and the tag in view, every command under still.
            return (np.clip(wrap(face - heading) / (world2d.TURN * world2d.DECIDE), -limit, limit),
                    np.clip((c * off[0] + si * off[1]) / (world2d.FORWARD * world2d.DECIDE), -limit, limit),
                    np.clip((-si * off[0] + c * off[1]) / (world2d.SIDE * world2d.DECIDE), -limit, limit))
        for _ in range(AHEAD):
            options = [(dist[a, b], a, b) for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1)
                       if 0 <= a < size and 0 <= b < size]
            d, a, b = min(options)
            if d >= dist[i, j]:
                break
            i, j = a, b
        aim = np.array([-half + GRID * i, -half + GRID * j]) - pos
        if hold and np.hypot(*off) < NEAR:
            # Near: slide straight on, turning to the tag.
            ahead = (c * off[0] + si * off[1]) / (world2d.FORWARD * world2d.DECIDE)
            side = (-si * off[0] + c * off[1]) / (world2d.SIDE * world2d.DECIDE)
            scale = max(1.0, abs(ahead), abs(side))
            return (np.clip(wrap(face - heading) / (world2d.TURN * world2d.DECIDE), -1, 1), ahead / scale,
                    side / scale)
        err = wrap(math.atan2(aim[1], aim[0]) - heading)
        if stuck:
            # Walking and not moving: pressed against something the way does not see; back off a little.
            self.backing[k], self.since[k] = BACK, -BACK
            return (0.5, -1.0, 0.0)
        # Turning hard, it turns on the spot first: walking on, it would circle its aim.
        return (np.clip(err / (world2d.TURN * world2d.DECIDE), -1, 1),
                max(0.0, math.cos(err)) if abs(err) < TURN_FIRST else 0.0,
                np.clip(math.sin(err) * world2d.FORWARD / world2d.SIDE, -1, 1) if abs(err) < 1.0 else 0.0)


# The oracle on six legs (exp466, item 16): the way the mat rule keeps (flat.WAY_HALF_WIDTH) is the least room it walks
# through, a cell's cost rising as the square of how far it is inside LEGS_ROOM (m) of something, LEGS_PENALTY times at
# the way's edge, so it keeps to the middle of a passage, and LEGS_SQUEEZE more below LEGS_TIGHT (m, the legs' reach, as
# between a chair's legs), LEGS_BLOCKED where the body would be inside something; it walks (and turns) at LEGS_SLOWEST
# of full speed at the way's edge, full speed from LEGS_SLOW m of room, and below LEGS_TIGHT steps sideways up the room,
# LEGS_CENTRE of the way to LEGS_TIGHT in a decision, less within LEGS_MIDDLE (m) of the most room LEGS_LOOK (m) up it,
# and not within LEGS_DOCKING (m) of a lit mat; it lies down only within LEGS_ON (m) of its spot and having moved less
# than LEGS_SETTLED (m) in a decision, and gets up after LEGS_UNCHARGED s lying on a lit mat without charge (off it).
LEGS_ROOM = 0.5
LEGS_PENALTY = 20.0
LEGS_TIGHT = 0.35
LEGS_SQUEEZE = 200.0
LEGS_BLOCKED = 1e6
LEGS_CENTRE = 0.5
LEGS_LOOK = 0.15
LEGS_MIDDLE = 0.05
LEGS_DOCKING = 0.3
LEGS_SLOW = 0.45
LEGS_SLOWEST = 0.3
LEGS_ON = 0.1
LEGS_SETTLED = 0.01
LEGS_UNCHARGED = 20.0


class LegsOracle(Oracle):
    """The oracle that knows the flat, the mats and whether each gives charge, harvesting (Oracle's harvest), its way
    and speed kept for six legs (the constants above)."""

    def __init__(self, copies=1, model=None, seen_only=False):
        # seen_only: the second oracle (exp466, addendum 64), the map and its pose known, the mats only once seen.
        super().__init__(copies, seen_only=seen_only, sleep=True, knows="all", model=model, harvest=True)
        self.uncharged = None

    # Its costs run far above BLOCKED: a cell it cannot pass costs LEGS_BLOCKED instead.
    FAR = LEGS_BLOCKED * GRID
    # It never gives up a mat whose way crosses a cell too narrow for the legs: the judge's mats are reachable
    # WAY_HALF_WIDTH clear on flat's lattice, which its own grid can miss by a hair, and waiting instead ran its battery
    # out (exp466, flat 8).
    GIVE_UP = np.inf
    # From 10 % charge it set off to explore facing away from a mat a metre behind it, and died (exp466, flat 5).
    LOOK_FIRST = SPIN

    @staticmethod
    def costs(gap, clear):
        from spider import flat
        way = flat.WAY_HALF_WIDTH
        inside = np.clip((LEGS_ROOM - gap) / (LEGS_ROOM - way), 0.0, None)
        # Narrower than the legs' reach (between a chair's legs), a cell is taken only where there is no other way.
        return np.where(gap >= way, 1.0 + LEGS_PENALTY * inside ** 2 + np.where(gap < LEGS_TIGHT, LEGS_SQUEEZE, 0.0),
                        LEGS_BLOCKED)

    def room(self, truth, k, pos):
        half = float(truth["half"][k])
        size, gap = self.gaps(half, *self.world(k, truth))
        i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos)
        return gap, size, half, i, j

    @staticmethod
    def room_at(gap, size, half, pos):
        """The room (m) at pos, between the grid's cells (bilinear)."""
        x, y = (min(max((v + half) / GRID, 0.0), size - 1.0) for v in pos)
        i, j = min(int(x), size - 2), min(int(y), size - 2)
        u, v = x - i, y - j
        return float((1 - u) * (1 - v) * gap[i, j] + u * (1 - v) * gap[i + 1, j] + (1 - u) * v * gap[i, j + 1]
                     + u * v * gap[i + 1, j + 1])

    def back_off(self, k, truth, pos, heading):
        # Away from what is nearest, no turning: turning there, the legs sweep it.
        gap, size, half, i, j = self.room(truth, k, pos)
        a0, a1, b0, b1 = max(i - 1, 0), min(i + 1, size - 1), max(j - 1, 0), min(j + 1, size - 1)
        away = np.array([gap[a1, j] - gap[a0, j], gap[i, b1] - gap[i, b0]])
        if not np.hypot(*away):
            return (0.0, -1.0, 0.0)
        away /= np.hypot(*away)
        c, si = math.cos(heading), math.sin(heading)
        ahead, side = c * away[0] + si * away[1], -si * away[0] + c * away[1]
        scale = max(abs(ahead) * world2d.SIDE / world2d.FORWARD, abs(side), 1e-9)
        return (0.0, ahead * world2d.SIDE / world2d.FORWARD / scale * LEGS_SLOWEST,
                side / scale * LEGS_SLOWEST)

    def walk(self, s):
        command = super().walk(s)
        truth = s["truth"]
        from spider import flat
        for k in range(len(command)):
            if not s["alive"][k] or self.backing[k] > 0:
                continue
            gap, size, half, i, j = self.room(truth, k, s["pos"][k])
            speed = np.clip(LEGS_SLOWEST + (1 - LEGS_SLOWEST) * (gap[i, j] - flat.WAY_HALF_WIDTH)
                            / (LEGS_SLOW - flat.WAY_HALF_WIDTH), LEGS_SLOWEST, 1.0)
            # Turning sweeps the legs round: as slow as the walk.
            command[k] = np.clip(command[k], -speed, speed)
            lit = truth["gone"][k] <= 0
            if self.seen_only:
                lit = lit & self.known[k]
            near = lit.any() and np.hypot(*(truth["dock"][k][lit] - s["pos"][k]).T).min() < LEGS_DOCKING
            if gap[i, j] < LEGS_TIGHT and not near:
                # Within the legs' reach of something: step sideways up the room by how tight it is, fading within
                # LEGS_MIDDLE of the passage's middle (the most room up the slope within LEGS_LOOK), else it zigzagged
                # from side to side of a passage narrower than LEGS_TIGHT (exp466, flat 12). Not by a mat it goes to:
                # mats are MAT_CLEAR from the posts, and centring there kept it from settling (flat 1).
                a0, a1, b0, b1 = max(i - 1, 0), min(i + 1, size - 1), max(j - 1, 0), min(j + 1, size - 1)
                up = np.array([gap[a1, j] - gap[a0, j], gap[i, b1] - gap[i, b0]])
                if np.hypot(*up):
                    up /= np.hypot(*up)
                    heading = s["heading"][k]
                    lateral = -math.sin(heading) * up[0] + math.cos(heading) * up[1]
                    here = self.room_at(gap, size, half, s["pos"][k])
                    middle = max(self.room_at(gap, size, half, s["pos"][k] + t * up)
                                 for t in np.linspace(0.0, LEGS_LOOK, 7)) - here
                    step = (LEGS_TIGHT - gap[i, j]) * min(1.0, max(middle, 0.0) / LEGS_MIDDLE)
                    command[k, 2] = np.clip(command[k, 2] + LEGS_CENTRE * lateral * step
                                            / (world2d.SIDE * world2d.DECIDE), -1.0, 1.0)
        return command

    def decide(self, s):
        # The true pose, not the odometry's (SPIDER_ODOMETRY): pushing a chair's leg, that drifts metres.
        truth = s["truth"]
        s = dict(s, pos=truth["pos"], heading=truth["heading"])
        if self.backing is not None:
            # Struck something awake: away from it at once, not on (a door's jamb struck again and again, exp466).
            bumped = (np.asarray(s["bumped"]) > 0) & ~(np.asarray(s["asleep"]) > 0) & (self.backing == 0)
            self.backing[bumped], self.since[bumped] = BACK, -BACK
        command = self.walk(s)
        n = len(command)
        if self.uncharged is None:
            self.uncharged = np.zeros(n)
        lit = truth["gone"] <= 0
        apart = np.linalg.norm(s["pos"][:, None] - truth["dock"], axis=2)
        if self.seen_only:
            lit &= self.known
        dist = np.where(lit, apart, np.inf).min(axis=1)
        asleep = np.asarray(s["asleep"]) > 0
        moved = np.linalg.norm(self.trail[-1] - self.trail[-2], axis=1) if len(self.trail) > 1 else np.zeros(n)
        charging = np.asarray(s.get("charging", np.ones(n))) > 0
        self.uncharged = np.where(asleep & (dist < np.inf) & ~charging, self.uncharged + world2d.DECIDE, 0.0)
        off = self.uncharged > LEGS_UNCHARGED
        # Lying on a lit mat it stays; it gets down only settled on it; every mat dark, it waits where it is (seen_only:
        # every mat it knows dark, on the one it has walked to, Oracle's waiting).
        idle = (self.waiting & (np.where(self.known, apart, np.inf).min(axis=1) < ON * truth["pad"])
                if self.seen_only else ~lit.any(axis=1))
        wish = (asleep & (dist < ON * truth["pad"]) | (dist < LEGS_ON) & (moved < LEGS_SETTLED) | idle) & ~off
        self.uncharged[off] = 0.0
        command[wish] = 0.0
        return np.concatenate([command, np.where(wish, 1.0, -1.0)[:, None]], axis=1)
