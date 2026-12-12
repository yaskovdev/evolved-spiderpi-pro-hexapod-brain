"""A teacher that knows the world (experiment 51): where every charging plate, wall and post is, which tags are there.
It goes the shortest way that keeps CLEAR from everything to the nearest plate there is, and stays on it with commands
under the dock's still, correcting the gait's drift. What no brain can do (it sees only its sensors); what it scores is
the ceiling of the world, and its moves are what a student (spider.distil) can copy."""
import heapq
import math

import numpy as np

from spider import world2d

# Keeps this far between its centre and anything (m): the body (RADIUS), touching's margin and a little more.
CLEAR = world2d.RADIUS + 0.06 + 0.05
GRID = 0.05
# Cells too near something cost PENALTY times as much, cells where the body would be inside something BLOCKED (not
# forbidden: a robot inside one must still get out).
PENALTY = 20.0
BLOCKED = 1000.0
# How far (cells) it looks for a cell it can stand on when its own counts as inside something.
SNAP = 3
# How far along the way it aims (cells), and how near the plate's centre it holds (a share of the pad's radius).
AHEAD = 6
HOLD = 0.3
# How far from the plate's centre it may stand (a share of the pad's radius), and how much further (m) a plate counts
# where it cannot stand without touching.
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


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Oracle:
    def __init__(self, copies=1):
        self.copies = copies
        self.fields = {}
        self.trail, self.backing, self.since = None, None, None
        self.waits = {}

    @staticmethod
    def gaps(half, centres, radii):
        """The grid's size and every cell's room (m) to the nearest wall or post."""
        size = int(math.ceil(2 * half / GRID)) + 1
        xs = -half + GRID * np.arange(size)
        x, y = np.meshgrid(xs, xs, indexing="ij")
        gap = half - np.maximum(np.abs(x), np.abs(y))
        for c, r in zip(centres, radii):
            if r > 0:
                gap = np.minimum(gap, np.hypot(x - c[0], y - c[1]) - r)
        return size, gap

    def refuge(self, half, centres, radii, pos):
        """Where it waits when no plate can be reached: the roomiest point it can reach (drift would take it into a
        wall if it stood anywhere)."""
        size, gap = self.gaps(half, centres, radii)
        dist, _, _ = self.field(half, centres, radii, pos)
        score = np.minimum(gap, ROOMY) - 0.01 * dist
        score[dist >= BLOCKED * GRID] = -np.inf
        i, j = np.unravel_index(np.argmax(score), score.shape)
        return np.array([-half + GRID * i, -half + GRID * j])

    def field(self, half, centres, radii, target):
        """The way's length (m) from every cell to target over a grid of the arena, cells near something PENALTY
        times as costly."""
        key = (round(float(half), 3), tuple(np.round(target, 3)), np.round(radii, 3).tobytes(),
               np.round(centres, 3).tobytes())
        if key in self.fields:
            return self.fields[key]
        size, gap = self.gaps(half, centres, radii)
        cost = np.where(gap >= CLEAR, 1.0, np.where(gap >= world2d.RADIUS, PENALTY, BLOCKED))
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
        """The point of the plate (within ON of its radius) nearest its centre that keeps CLEAR from everything, and
        whether there is one (else the clearest)."""
        rings = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in np.linspace(0.02, ON * pad, 6)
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
        truth = s["truth"]
        pos, heading = s["pos"], s["heading"]
        command = np.zeros((len(pos), 3))
        pad, still = truth["pad"], truth["still"]
        if self.trail is None:
            self.trail, self.backing, self.since = [], np.zeros(len(pos), int), np.zeros(len(pos), int)
        self.trail = (self.trail + [pos.copy()])[-STUCK:]
        self.since += 1
        stuck = (self.since >= STUCK) & (np.linalg.norm(self.trail[-1] - self.trail[0], axis=1) < 0.03)
        for k in range(len(pos)):
            if not s["alive"][k]:
                continue
            if self.backing[k] > 0:
                self.backing[k] -= 1
                command[k] = (0.5, -1.0, 0.0)
                continue
            half = float(truth["half"][k])
            there = np.nonzero(truth["gone"][k] <= 0)[0]
            if len(there) == 0:
                continue
            best = None
            for f in there:
                target, clear = self.spot(half, truth["centres"][k], truth["radii"][k], truth["dock"][k, f], pad)
                dist, size, inside = self.field(half, truth["centres"][k], truth["radii"][k], target)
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
            if length >= BLOCKED * GRID:
                # Every way to a plate goes through something: no charging here, so it waits somewhere roomy.
                world = (k, float(half), truth["centres"][k].tobytes(), truth["radii"][k].tobytes())
                if world not in self.waits:
                    self.waits[world] = self.refuge(half, truth["centres"][k], truth["radii"][k], pos[k])
                target = self.waits[world]
                dist, size, _ = self.field(half, truth["centres"][k], truth["radii"][k], target)
                i, j = (min(max(int(round((v + half) / GRID)), 0), size - 1) for v in pos[k])
                face, limit = heading[k], 1.0
            c, si = math.cos(heading[k]), math.sin(heading[k])
            off = target - pos[k]
            if np.hypot(*off) < HOLD * pad:
                # On the plate: hold its centre and the tag in view, every command under still.
                command[k] = (np.clip(wrap(face - heading[k]) / (world2d.TURN * world2d.DECIDE), -limit, limit),
                              np.clip((c * off[0] + si * off[1]) / (world2d.FORWARD * world2d.DECIDE), -limit, limit),
                              np.clip((-si * off[0] + c * off[1]) / (world2d.SIDE * world2d.DECIDE), -limit, limit))
                continue
            for _ in range(AHEAD):
                options = [(dist[a, b], a, b) for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1)
                           if 0 <= a < size and 0 <= b < size]
                d, a, b = min(options)
                if d >= dist[i, j]:
                    break
                i, j = a, b
            aim = np.array([-half + GRID * i, -half + GRID * j]) - pos[k]
            if np.hypot(*off) < NEAR:
                # Near: slide straight on, turning to the tag.
                aim = off
                ahead = (c * aim[0] + si * aim[1]) / (world2d.FORWARD * world2d.DECIDE)
                side = (-si * aim[0] + c * aim[1]) / (world2d.SIDE * world2d.DECIDE)
                scale = max(1.0, abs(ahead), abs(side))
                command[k] = (np.clip(wrap(face - heading[k]) / (world2d.TURN * world2d.DECIDE), -1, 1),
                              ahead / scale, side / scale)
                continue
            err = wrap(math.atan2(aim[1], aim[0]) - heading[k])
            if stuck[k]:
                # Walking and not moving: pressed against something the way does not see; back off a little.
                self.backing[k], self.since[k] = BACK, -BACK
                command[k] = (0.5, -1.0, 0.0)
                continue
            # Turning hard, it turns on the spot first: walking on, it would circle its aim.
            command[k] = (np.clip(err / (world2d.TURN * world2d.DECIDE), -1, 1),
                          max(0.0, math.cos(err)) if abs(err) < TURN_FIRST else 0.0,
                          np.clip(math.sin(err) * world2d.FORWARD / world2d.SIDE, -1, 1) if abs(err) < 1.0 else 0.0)
        return command
