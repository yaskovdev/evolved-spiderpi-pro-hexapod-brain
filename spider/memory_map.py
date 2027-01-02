"""
The brain's memory of its flat (Plan item 26): the map of the floor and walls (a grid of evidence, log-odds, free below
0, an obstacle above OBSTACLE), the floor looked at (the frontier's), the walls' sides faced, and the plates (food)
with when each is expected to relight. fast_reflex.step calls remember for each robot every decision, before it
decides; MemoryMap holds the arrays (one row a robot) and gives the map to whoever else reads it: the real robot's
brain (robot/live_brain.py), the diagnostics (spider.map_diag, spider.pose_error) and the tests. FastReflex holds a
MemoryMap and passes its arrays to step, the same objects, so the two never differ.

The geometry (cell, cone, camera_ray), the way over the map (path) and the frontier (reach, look, face_walls) live here;
fast_reflex imports them back, so every older import keeps working.
"""
import heapq
import math
import os

import numpy as np
from numba import njit, prange

from spider import forage2d, world2d
from spider.planner2d import (APPROACH, BLOCK, CELL, EXTENT, FREE, GRID, GROWTH_LIMIT, LIMIT, OBSTACLE, OCCUPIED,
                              RADIUS, SONAR_MAX, SONAR_X, TAG_LIMIT, UNLOOKED)

CAMERA_X, FIELD, REACH, SLANT = forage2d.CAMERA_X, forage2d.FIELD, forage2d.REACH, forage2d.SLANT
# SPIDER_POSE_FIX=1: the brain mends the dead-reckoned pose it is told by the walls' axes (spider/pose_fix.py; exp217);
# 2: and the position by matching its rays' ends to the ones it saw before; 3: the heading by the walls and the position
# by the plates' marks, as it starts to charge on one; 4: the heading by the walls through a Kalman filter;
# 5: the walls read, nothing mended (a control); 6: 4 and 3's marks (exp221); 7: 4 and 2's position (exp222);
# 8: 4 with a bias for each kind of walking (exp224); 9: 4 with the gyro's turn scale (exp228).
POSE_FIX = int(os.environ.get("SPIDER_POSE_FIX") or 0)
# SPIDER_MAT_SLAM: the position and the plates' marks estimated together (spider/mat_slam.py; Plan item 30, exp260).
MAT_SLAM = bool(os.environ.get("SPIDER_MAT_SLAM"))
# SPIDER_STICKY_WALLS: a ray's free floor never takes a cell held as an obstacle below OBSTACLE; only the body standing
# on it does (exp222: with a drifting told position the rays wear the walls drawn before away and reopen the frontier).
STICKY_WALLS = bool(os.environ.get("SPIDER_STICKY_WALLS"))
# SPIDER_WAY_SIGHT: the way's first steps go straight to the farthest of its first AHEAD cells the straight line to
# which costs no more than the way there (path's line_cost: the way's own prices, Theta*'s line of sight in a costmap),
# rather than the farthest the line to which crosses no cell near an obstacle (clear). With a margin as wide as the
# body every cell round a chair or a wall is near, so from beside one no line is clear and the robot walks the grid
# cell by cell in eighths of a turn (exp265: with margin 3 it turned sharply in 42 % of its decisions, not 25 %). On
# since exp266 (with margin 3 it took back 36 of the 126 lives the margin cost); SPIDER_WAY_SIGHT=0 the old rule.
WAY_SIGHT = os.environ.get("SPIDER_WAY_SIGHT", "1") != "0"
# With map_forget the map fades at most this often (s), all its cells at once.
FORGET_EVERY = 60.0
# The battery as a noisy voltage tells it (forage2d.VOLTAGE_NOISE, 0.0106 a reading on the robot): the brain takes an
# exponential mean over SMOOTH s, as with the true charge a rise of 0.01 in a decision (remember's ate) never comes
# from the noise (its sd 0.0014 so, not 0.015 reading to reading).
SMOOTH = 30.0
# With forage2d.STOCK_UNSEEN the world's "charging" is only the belly's contact with a mat, empty or not; the brain
# tells whether energy comes in by the voltage's history (EnergyFlow), and its "charging" is the two together.
# Lying on a mat, the mean reading of each FLOW_BLOCK s against the block before: a rise under FLOW_RISE, below
# FLOW_FULL (full, the rest of a charge goes to offspring and the reading cannot rise), means the mat is empty. On
# the judge's battery a full mat raises a block's mean by 0.0070 and an empty one drops it by 0.0021 (lying's drain
# 4.6e-5 a s, a charge 9.3e-5, a mat's refill 3.2e-5), the difference of two means sd 0.0012 at 0.0106 a reading:
# each is 3.7 sd from FLOW_RISE.
FLOW_BLOCK, FLOW_RISE, FLOW_FULL = 150.0, 0.0024, 0.97


class EnergyFlow:
    """Whether energy comes in to each of n robots lying on a mat, from the battery's readings alone (see
    FLOW_BLOCK): once a block's mean rises too little it holds none comes in till the contact ends."""

    def __init__(self, n):
        self.touching, self.flowing = np.zeros(n, bool), np.ones(n, bool)
        self.start, self.total, self.count = np.zeros(n), np.zeros(n), np.zeros(n)
        self.last = np.full(n, np.nan)

    def __call__(self, now, battery, contact):
        """The contact (n, above 0 touching) where energy comes in, as floats."""
        on = np.asarray(contact) > 0
        fresh = on & ~self.touching
        self.start[fresh], self.total[fresh], self.count[fresh] = now, 0.0, 0.0
        self.last[fresh], self.flowing[fresh] = np.nan, True
        self.total[on] += np.asarray(battery, float)[on]
        self.count[on] += 1
        done = on & (now - self.start >= FLOW_BLOCK) & (self.count > 0)
        mean = self.total / np.maximum(self.count, 1)
        empty = done & np.isfinite(self.last) & (mean - self.last < FLOW_RISE) & (mean < FLOW_FULL)
        self.flowing[empty] = False
        self.last[done], self.start[done], self.total[done], self.count[done] = mean[done], now, 0.0, 0.0
        self.touching = on
        return (on & self.flowing).astype(float)


def truth_of(o, what):
    """The world's truth (forage2d.run's) for an oracle's flag (what), which the judge (SPIDER_SENSORS_ONLY) does not
    give: a judged brain with one fails here."""
    if "truth" not in o:
        raise ValueError(f"{what} is an oracle's: the judge (SPIDER_SENSORS_ONLY) tells the brain only its sensors")
    return o["truth"]
SONAR_STEPS = len(np.arange(0.0, SONAR_MAX, CELL / 2))
# The frontier's look (look) and face_walls go out to the assumed reach, read or not (forage2d.TAG_REACH).
CAMERA_STEPS = len(np.arange(0.0, forage2d.TAG_REACH, CELL / 2))
BLOCKS = GRID // BLOCK
TOUCHED = 3 + SONAR_STEPS + 1 + 5
# The sonar's cone (cone): its half-angle, the world's nominal one, and bounds (twice the most measured) on the cells on
# its arc and in all of it.
CONE = float(world2d.SONAR_RAYS[-1])
ARC = int(2 * (2 * CONE * (SONAR_MAX + CELL) / CELL + 3))
CONE_CELLS = int(2 * (SONAR_MAX + CELL) ** 2 * CONE / CELL ** 2) + ARC


@njit(cache=True, inline="always")
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True, inline="always")
def cell(x, y):
    i = math.floor((x + EXTENT) / CELL)
    j = math.floor((y + EXTENT) / CELL)
    inside = 0 <= i < GRID and 0 <= j < GRID
    return min(max(i, 0), GRID - 1) * GRID + min(max(j, 0), GRID - 1), inside


# The way: cells the map holds as OCCUPIED as one echo, grown by INFLATE cells (the body), cost PENALTY times as much to
# cross (not forbidden: the map is often wrong, and a robot inside one must still get out). The way's first steps: the
# farthest of its first AHEAD cells in a straight clear line. With a wall cost (--wall-cost, issue 49) a step into an
# occupied cell itself costs that many free steps more, scaled by how sure the map is of it (LIMIT: all of it).
# INFLATE's 0.2 m is less than the body's radius (world2d.RADIUS, 0.28 m), so a way along a mapped wall can rub it (a
# cell 2 across and 1 along is 0.22 m off); --way-margin grows the cells by that many instead (3: 0.32 m off). With an
# unknown cost (--unknown-cost, issue 49) a step into a cell the map holds no evidence of (exactly 0) costs that many
# free steps instead of one: the way keeps to the floor it knows rather than cut through the unseen, where walls it has
# not mapped may stand.
INFLATE = 2
PENALTY = 20.0
AHEAD = 15


@njit(cache=True)
def blocked(g, i, j, r):
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= r * r:
                a, b = i + di, j + dj
                if 0 <= a < GRID and 0 <= b < GRID and g[a * GRID + b] > OBSTACLE:
                    return True
    return False


@njit(cache=True, inline="always")
def evidence(v):
    """All reach reads of a map cell's evidence v: free (below 0), none (0), unsure (up to OBSTACLE) or an obstacle."""
    return 0 if v < 0.0 else 1 if v == 0.0 else 2 if v <= OBSTACLE else 3


@njit(cache=True, inline="always")
def relight_at(until, misses, regrow, growth, after):
    """When a plate the memory holds dark until until relights: then (after below 0), or after s from when the memory
    found it dark (the hold it then set, regrow times e to growth times its misses, before until)."""
    if after < 0:
        return until
    return until - regrow * math.exp(min(growth * misses, GROWTH_LIMIT)) + after


@njit(cache=True)
def cone(g, ox, oy, cos_h, sin_h, reading, touched, t_count, old=None):
    """An echo at range reading from the sonar at (ox, oy) facing (cos_h, sin_h) in one robot's map g, by its cone
    (Moravec and Elfes, 1985): the echo came from somewhere on the arc at that range across the cone, so the evidence
    of one echo (OCCUPIED) is split over the arc's cells, and the cone's inside is free. A cell is in the cone if its
    centre is within CONE of the heading or half a cell of the centre line; on the arc if it is within half a cell of
    the range, free if a cell nearer. Returns t_count with the cells it marked put in touched (and, given old, what
    each held before)."""
    reach = reading + CELL / 2
    xs = (ox, ox + reach * (cos_h * math.cos(CONE) + sin_h * math.sin(CONE)),
          ox + reach * (cos_h * math.cos(CONE) - sin_h * math.sin(CONE)))
    ys = (oy, oy + reach * (sin_h * math.cos(CONE) - cos_h * math.sin(CONE)),
          oy + reach * (sin_h * math.cos(CONE) + cos_h * math.sin(CONE)))
    i0 = max(int(math.floor((min(xs) - CELL + EXTENT) / CELL)), 0)
    i1 = min(int(math.floor((max(xs) + CELL + EXTENT) / CELL)), GRID - 1)
    j0 = max(int(math.floor((min(ys) - CELL + EXTENT) / CELL)), 0)
    j1 = min(int(math.floor((max(ys) + CELL + EXTENT) / CELL)), GRID - 1)
    spread = math.tan(CONE)
    arc = np.empty(ARC, np.int64)
    n = 0
    for i in range(i0, i1 + 1):
        x = -EXTENT + (i + 0.5) * CELL - ox
        for j in range(j0, j1 + 1):
            y = -EXTENT + (j + 0.5) * CELL - oy
            along = x * cos_h + y * sin_h
            across = abs(y * cos_h - x * sin_h)
            if along <= 0.0 or (across > along * spread and across > CELL / 2):
                continue
            d = math.sqrt(along * along + across * across)
            if d < reading - CELL:
                if old is not None:
                    old[t_count] = g[i * GRID + j]
                g[i * GRID + j] += FREE
                touched[t_count] = i * GRID + j
                t_count += 1
            elif reading - CELL / 2 <= d < reach and n < ARC:
                arc[n] = i * GRID + j
                n += 1
    for q in range(n):
        if old is not None:
            old[t_count] = g[arc[q]]
        g[arc[q]] += OCCUPIED / n
        touched[t_count] = arc[q]
        t_count += 1
    return t_count


@njit(cache=True)
def camera_ray(g, ex, ey, a, reading, margin, touched, t_count, old=None):
    """The camera as a range finder (forage2d.wall_ranges, experiment 77) along its ray from (ex, ey) at the angle a in
    one robot's map g, like the sonar's: free up to a cell short of the reading, occupied at it (at
    forage2d.WALL_REACH, none: free only). With a margin, free only up to a cell short of the reading over 1 + margin:
    a reading may be that much too far (forage2d.MEASURED_PLACE; past MEASURED_SURE a wall missed reads WALL_REACH),
    and the floor held free past a wall lets the way out of the flat through it (experiment 141, issue 57). Returns
    t_count with the cells it marked put in touched (and, given old, what each held before)."""
    free_to = reading / (1.0 + margin) - CELL
    for q in range(CAMERA_STEPS):
        d = q * (CELL / 2)
        if d < free_to:
            k, inside = cell(ex + d * math.cos(a), ey + d * math.sin(a))
            if inside:
                if old is not None:
                    old[t_count] = g[k]
                g[k] += FREE
                touched[t_count] = k
                t_count += 1
    if reading < forage2d.WALL_REACH - 0.01:
        k, inside = cell(ex + reading * math.cos(a), ey + reading * math.sin(a))
        if inside:
            if old is not None:
                old[t_count] = g[k]
            g[k] += OCCUPIED
            touched[t_count] = k
            t_count += 1
    return t_count


@njit(cache=True)
def clear(g, x0, y0, x1, y1, r):
    """Whether the straight line between two points crosses no obstacle grown by r cells."""
    steps = int(math.ceil(math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / (CELL / 2))) + 1
    for q in range(steps + 1):
        t = q / steps
        k, inside = cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
        if inside and blocked(g, k // GRID, k % GRID, r):
            return False
    return True


@njit(cache=True, inline="always")
def price_of(g, near, v, wall, r, unknown):
    """What the way pays to step into cell v, in free steps (path's prices; near: v's cache of blocked, -1 unknown)."""
    if near[v] < 0:
        near[v] = 1 if blocked(g, v // GRID, v % GRID, r) else 0
    price = (unknown if g[v] == 0.0 else 1.0) + PENALTY * near[v]
    if wall > 0.0 and g[v] > OBSTACLE:
        price += wall * (min(g[v], LIMIT) - OBSTACLE) / (LIMIT - OBSTACLE)
    return price


@njit(cache=True)
def line_cost(g, near, x0, y0, x1, y1, wall, r, unknown, start):
    """What the straight line between two points costs at the way's prices (price_of), in free steps: each cell's
    price times the length (cells) of the line within it, sampled every half a cell; the start cell's own is not paid,
    as the way does not pay it. Off the grid a step costs a free one."""
    length = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / CELL
    steps = int(math.ceil(2 * length)) + 1
    total = 0.0
    for q in range(1, steps + 1):
        t = (q - 0.5) / steps
        k, inside = cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
        if k == start:
            continue
        total += (price_of(g, near, k, wall, r, unknown) if inside else 1.0) * length / steps
    return total


@njit(cache=True)
def path(g, px, py, tx, ty, wall, r, unknown=1.0, sight=False):
    """A shortest way over the map g (one robot's grid) from (px, py) to (tx, ty) by A*: its length (m), the
    direction (world radians) of its first steps and how many of its cells are obstacles themselves, not only near
    one (more than zero: the map holds the target as cut off). wall: the wall cost (0: none, as a near cell). r: how
    many cells round an obstacle are near it (INFLATE). unknown: what a step into a cell the map holds no evidence of
    costs, in free steps (at least 1, or A*'s guess of the rest overshoots). sight: the first steps by the way's prices
    (line_cost, WAY_SIGHT), else by a line clear of near cells (clear)."""
    if clear(g, px, py, tx, ty, r):
        return math.sqrt((tx - px) ** 2 + (ty - py) ** 2), math.atan2(ty - py, tx - px), 0
    start, _ = cell(px, py)
    goal, _ = cell(tx, ty)
    gi, gj = goal // GRID, goal % GRID
    cost = np.full(GRID * GRID, np.inf)
    parent = np.full(GRID * GRID, -1, np.int64)
    known = np.full(GRID * GRID, -1, np.int8)
    done = np.zeros(GRID * GRID, np.bool_)
    cost[start] = 0.0
    heap = [(0.0, start)]
    while len(heap) > 0:
        _, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == goal:
            break
        ui, uj = u // GRID, u % GRID
        for di in range(-1, 2):
            for dj in range(-1, 2):
                vi, vj = ui + di, uj + dj
                if (di == 0 and dj == 0) or not (0 <= vi < GRID and 0 <= vj < GRID):
                    continue
                v = vi * GRID + vj
                if done[v]:
                    continue
                price = price_of(g, known, v, wall, r, unknown)
                c = cost[u] + (1.4142135623730951 if di != 0 and dj != 0 else 1.0) * price
                if c < cost[v]:
                    cost[v] = c
                    parent[v] = u
                    hi, hj = abs(vi - gi), abs(vj - gj)
                    heapq.heappush(heap, (c + max(hi, hj) + 0.41421356 * min(hi, hj), v))
    way = np.empty(GRID * GRID, np.int64)
    m = 0
    v = goal
    while v != start and v >= 0:
        way[m] = v
        m += 1
        v = parent[v]
    length = 0.0
    crossed = 0
    previous = start
    for q in range(m - 1, -1, -1):
        a, b = way[q], previous
        length += CELL * math.sqrt((a // GRID - b // GRID) ** 2 + (a % GRID - b % GRID) ** 2)
        previous = a
        if g[a] > OBSTACLE:
            crossed += 1
    at = way[m - 1] if m > 0 else goal
    for q in range(max(m - AHEAD, 0), m):
        v = way[q]
        x, y = (v // GRID + 0.5) * CELL - EXTENT, (v % GRID + 0.5) * CELL - EXTENT
        if (line_cost(g, known, px, py, x, y, wall, r, unknown, start) <= cost[v] + 1e-9 if sight
                else clear(g, px, py, x, y, r)):
            at = v
            break
    x, y = (at // GRID + 0.5) * CELL - EXTENT, (at % GRID + 0.5) * CELL - EXTENT
    return length, math.atan2(y - py, x - px), crossed


@njit(cache=True, inline="always")
def open_beside(counts, i, j):
    """Whether one of cell (i, j)'s four neighbours lies in a block looked at less than UNLOOKED of."""
    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
        if 0 <= a < GRID and 0 <= b < GRID and counts[(a // BLOCK) * BLOCKS + b // BLOCK] < UNLOOKED * BLOCK * BLOCK:
            return True
    return False


@njit(cache=True)
def reach(g, looked, counts, px, py, hd, turn, r, unknown, free=False, faced=None, view=None, price=0.0,
          border=False):
    """The frontier along the way (--frontier-reach, issue 55): of the cells not looked at in blocks less than UNLOOKED
    looked at, the one cheapest to walk to from (px, py) over the map g (one robot's grid), as an index into g (-1:
    none can be reached). Its cost: the way's (path's, in metres: unknown and near cells as there) plus turn metres a
    radian off the heading hd. The way never enters a cell the map holds as an obstacle, nor cuts a corner between
    two, except within the body's radius of where it stands (it stands there, so that is free); so blocks behind a
    mapped wall or inside a mapped fixture are not frontier, whereas the nearest as the crow flies may lie there. A
    cell nearer than the body's radius is no frontier: the camera, ahead of the body, cannot look at it. With free
    (--frontier-free, experiment 137) the way goes on only from cells the map holds free (below 0), but within the
    body's radius: the frontier cell, which may be unknown, borders the free floor seen, as Yamauchi's (1997), and a
    gap the map has no evidence of in a wall not yet mapped (which the camera's look, unlike its range, passes)
    leads nowhere, as outside the flat. With faced (the robot's faced sides, see FACE_RAYS; --frontier-face) a
    viewpoint is frontier too, at any distance, its turn the one to face its wall, and price metres more (inf: only
    once no floor frontier can be reached, the cheapest then); view (2) then takes the wall cell and side it faces if
    the frontier found is a viewpoint, else -1. With border (--frontier-border, issue 58) a cell not looked at in a
    block looked at enough is frontier too when one of its four neighbours lies in a block that is not: at a doorway
    the near side's blocks close while their cells across it are not looked at, and with free the way to the open
    blocks past it then has no cell to go through."""
    start, _ = cell(px, py)
    si, sj = start // GRID, start % GRID
    body = int(math.ceil(RADIUS / CELL))
    cost = np.full(GRID * GRID, np.inf)
    near = np.full(GRID * GRID, -1, np.int8)
    done = np.zeros(GRID * GRID, np.bool_)
    cost[start] = 0.0
    heap = [(0.0, start)]
    best, found = np.inf, -1
    spare_cost, spare, spare_w, spare_side = np.inf, -1, -1, -1
    if view is not None:
        view[0], view[1] = -1, -1
    while len(heap) > 0:
        c, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if c * CELL >= best:
            break
        ui, uj = u // GRID, u % GRID
        x, y = (ui + 0.5) * CELL - EXTENT, (uj + 0.5) * CELL - EXTENT
        if looked[u] == 0 and (counts[(ui // BLOCK) * BLOCKS + uj // BLOCK] < UNLOOKED * BLOCK * BLOCK
                               or (border and open_beside(counts, ui, uj))) \
                and (x - px) ** 2 + (y - py) ** 2 >= RADIUS ** 2:
            total = c * CELL + turn * abs(wrap(math.atan2(y - py, x - px) - hd))
            if total < best:
                best, found = total, u
                if view is not None:
                    view[0], view[1] = -1, -1
        if faced is not None and view is not None and g[u] < 0.0:
            if near[u] < 0:
                near[u] = 1 if blocked(g, ui, uj, r) else 0
            if near[u] == 0:
                for side in range(4):
                    w = unfaced_wall(g, faced, ui, uj, side)
                    if w >= 0:
                        wx, wy = (w // GRID + 0.5) * CELL - EXTENT, (w % GRID + 0.5) * CELL - EXTENT
                        raw = c * CELL + turn * abs(wrap(math.atan2(wy - py, wx - px) - hd))
                        if raw + price < best:
                            best, found = raw + price, u
                            view[0], view[1] = w, side
                        if raw < spare_cost:
                            # For when the price keeps every viewpoint out and no floor frontier is found.
                            spare_cost, spare, spare_w, spare_side = raw, u, w, side
        if free and g[u] >= 0.0 and (ui - si) ** 2 + (uj - sj) ** 2 > body * body:
            continue
        for di in range(-1, 2):
            for dj in range(-1, 2):
                vi, vj = ui + di, uj + dj
                if (di == 0 and dj == 0) or not (0 <= vi < GRID and 0 <= vj < GRID):
                    continue
                v = vi * GRID + vj
                if done[v]:
                    continue
                diagonal = di != 0 and dj != 0
                wall = g[v] > OBSTACLE or (diagonal and (g[ui * GRID + vj] > OBSTACLE or g[vi * GRID + uj] > OBSTACLE))
                if wall and (vi - si) ** 2 + (vj - sj) ** 2 > body * body:
                    continue
                if near[v] < 0:
                    near[v] = 1 if blocked(g, vi, vj, r) else 0
                c_v = c + (1.4142135623730951 if diagonal else 1.0) * ((unknown if g[v] == 0.0 else 1.0) +
                                                                     PENALTY * near[v])
                if c_v < cost[v]:
                    cost[v] = c_v
                    heapq.heappush(heap, (c_v, v))
    if view is not None:
        if found < 0 and spare >= 0:
            found = spare
            view[0], view[1] = spare_w, spare_side
    return found


@njit(cache=True)
def reach_kept(kept, g, looked, counts, px, py, hd, turn, r, unknown, free, border):
    """reach without viewpoints, its last answer kept (kept: the robot's 2 x 5, a row for each free: whether it holds,
    px, py, hd, the answer) while the robot is where it was, to the bit, and its map has changed nothing reach reads:
    step lets it go when the kind of a cell's evidence changes, a cell is looked at or its counts change. Asleep or
    dead the robot does not move, and reach without a frontier left searches all the floor it can walk to, each
    decision (the profile of deaths in flat 8: the step's 18 ms took 57 % of the run)."""
    row = kept[1 if free else 0]
    if row[0] == 1.0 and row[1] == px and row[2] == py and row[3] == hd:
        return int(row[4])
    found = reach(g, looked, counts, px, py, hd, turn, r, unknown, free, border=border)
    row[0], row[1], row[2], row[3], row[4] = 1.0, px, py, hd, found
    return found


@njit(cache=True)
def look(g, looked, counts, ex, ey, hd, occlude, depth, known=False, through=0, limits=None):
    """The frontier's look: 7 camera rays from (ex, ey) across the field round the heading hd, out to TAG_REACH, mark
    the cells they pass looked at (counted in their blocks). With occlude (--occlude) a ray stops at the first cell the
    map g holds as an obstacle, else it passes walls into the next room; with depth too, it goes on depth steps
    (CELL / 2 each) past that cell first (--occlude-depth, experiment 139): the far half of a block on a wall, which
    the ray stopping at the wall's first cell never looks at, kept it frontier until the explorer walked up to it, one
    such walk per 0.4 m of wall (experiment 138). With known too (--occlude-known), past that cell it goes on only
    over cells the map knows (an obstacle's, one that may hold one, or free) and stops at the first it knows nothing
    of, looked at: depth alone looked at the next room's floor behind the wall too, whose unlooked rest then no longer
    bordered the floor held free, and a room behind a doorway, with its plates, went unexplored (experiment 140).
    With through too (--occlude-wall), it first goes on over any cells for through steps past that cell (a wall's
    thickness): known alone stopped at the first unknown cell in the outer wall or just past it, so the blocks on the
    wall stayed frontier, reached over the floor the camera's readings too far had mapped behind it (experiment 141).
    With limits (m, one for each ray), a ray goes no farther than its own: with --camera-margin a ray that reads no wall
    looks only as far as the map takes the floor free along it (camera_ray), else the unlooked floor beyond would not
    border the floor held free, and with --frontier-free no frontier could be reached (issue 57); with --look-near a ray
    at the camera's near limit looks no farther than it (experiment 181); with --look-reach no ray looks farther than
    the reach the brain takes the tags to be read within (experiment 194). Returns how many cells it looked at for the
    first time."""
    fresh = 0
    for ray in range(7):
        a = hd - FIELD + ray * (2 * FIELD / 6)
        stop, sure = -1, -1
        for q in range(CAMERA_STEPS):
            d = q * (CELL / 2)
            if limits is not None and d >= limits[ray]:
                break
            k, inside = cell(ex + d * math.cos(a), ey + d * math.sin(a))
            if inside and looked[k] == 0:
                looked[k] = 1.0
                counts[(k // GRID) // BLOCK * BLOCKS + (k % GRID) // BLOCK] += 1
                fresh += 1
            if known and stop >= 0 and q > sure and (not inside or g[k] == 0.0):
                break
            if occlude and stop < 0 and inside and g[k] > OBSTACLE:
                stop, sure = q + depth, q + through
            if 0 <= stop <= q:
                break
    return fresh


# The faced-wall frontier (--frontier-face, issue 53): a plate's tag hangs on a wall, and the camera reads it within
# REACH and at most SLANT off its face, whereas the floor looked at says little of the walls round it (a plate missed
# while the floor before it was held looked at: spider.deaths' missed). A side of a cell the map holds as an obstacle is
# faced once a camera ray (FACE_RAYS across the field, over the map) ends on it within REACH at most SLANT off that
# side's normal: faced (a robot's GRID * GRID) holds a bit a side, the side met by a ray going SIDE_I, SIDE_J. A
# viewpoint: a cell the map holds free, clear of obstacles (the way's margin), from which an unfaced side lies straight
# along its normal VIEW_NEAR to VIEW_FAR cells away, its cell with an obstacle next to it along the wall (a wall, not a
# speck). Within VIEW_AT (m) of the viewpoint it goes for, the robot turns to face that side.
FACE_RAYS = 37
SIDE_I = np.array([1, -1, 0, 0])
SIDE_J = np.array([0, 0, 1, -1])
VIEW_NEAR = 5
VIEW_FAR = 15
VIEW_AT = 0.3


@njit(cache=True, inline="always")
def obstacle(g, i, j):
    return 0 <= i < GRID and 0 <= j < GRID and g[i * GRID + j] > OBSTACLE


@njit(cache=True, inline="always")
def mark_faced(g, faced, i, j, side):
    """Marks the side of cell (i, j) a ray going side meets faced, if the cell before it is no obstacle."""
    if not obstacle(g, i - SIDE_I[side], j - SIDE_J[side]):
        faced[i * GRID + j] |= 1 << side


@njit(cache=True)
def face_walls(g, faced, ex, ey, hd, reach=np.inf):
    """The faced-wall frontier's look (--frontier-face): FACE_RAYS camera rays from (ex, ey) across the field round the
    heading hd, over the map g, each to the first cell it holds as an obstacle within forage2d.TAG_REACH (and short of
    reach, --look-reach), mark that cell's sides the ray meets at most SLANT off their normals faced (see FACE_RAYS),
    and the same sides of its obstacle neighbours along the wall, which the rays' gaps may skip (at TAG_REACH and SLANT
    they meet the wall 0.14 m apart). A ray from a camera inside an obstacle marks nothing."""
    least = math.cos(SLANT)
    for ray in range(FACE_RAYS):
        a = hd - FIELD + ray * (2 * FIELD / (FACE_RAYS - 1))
        ca, sa = math.cos(a), math.sin(a)
        for q in range(CAMERA_STEPS):
            d = q * (CELL / 2)
            if d >= reach:
                break
            k, inside = cell(ex + d * ca, ey + d * sa)
            if not inside:
                break
            if g[k] > OBSTACLE:
                i, j = k // GRID, k % GRID
                for side in range(4 if q > 0 else 0):
                    if ca * SIDE_I[side] + sa * SIDE_J[side] > least:
                        mark_faced(g, faced, i, j, side)
                        for along in (-1, 1):
                            ai, aj = i + along * SIDE_J[side], j + along * SIDE_I[side]
                            if obstacle(g, ai, aj):
                                mark_faced(g, faced, ai, aj, side)
                break


@njit(cache=True)
def unfaced_wall(g, faced, ui, uj, side):
    """The wall cell an unfaced side of which a viewpoint at (ui, uj) faces going side (see FACE_RAYS; -1: none)."""
    for q in range(1, VIEW_FAR + 1):
        wi, wj = ui + q * SIDE_I[side], uj + q * SIDE_J[side]
        if not (0 <= wi < GRID and 0 <= wj < GRID):
            return -1
        w = wi * GRID + wj
        if g[w] > OBSTACLE:
            if q < VIEW_NEAR or faced[w] & (1 << side) != 0:
                return -1
            if obstacle(g, wi + SIDE_J[side], wj + SIDE_I[side]) or obstacle(g, wi - SIDE_J[side], wj - SIDE_I[side]):
                return w
            return -1
    return -1


@njit(cache=True)
def know_walls(g, centres, radii):
    """The walls known from the start, as a robot that has lived in the flat for days knows them (--know-walls): every
    cell a post overlaps (centres, radii: each map's n x posts) held as occupied, as sure as the map gets (LIMIT)."""
    for r in range(g.shape[0]):
        for p in range(radii.shape[1]):
            x, y, rad = centres[r, p, 0], centres[r, p, 1], radii[r, p]
            if rad <= 0.0:
                continue
            i0, i1 = max(math.floor((x - rad + EXTENT) / CELL), 0), min(math.floor((x + rad + EXTENT) / CELL), GRID - 1)
            j0, j1 = max(math.floor((y - rad + EXTENT) / CELL), 0), min(math.floor((y + rad + EXTENT) / CELL), GRID - 1)
            for i in range(i0, i1 + 1):
                dx = max(abs(-EXTENT + (i + 0.5) * CELL - x) - CELL / 2, 0.0)
                for j in range(j0, j1 + 1):
                    dy = max(abs(-EXTENT + (j + 0.5) * CELL - y) - CELL / 2, 0.0)
                    if dx * dx + dy * dy < rad * rad:
                        g[r, i * GRID + j] = LIMIT


# The map cleaned of its false walls (--clean-map, issue 48; a diagnostic of what they cost, as --know-walls): a cell is
# on a true surface if its centre is within SURFACE of a post's edge or inside it (spider.map_diag's measure).
SURFACE = 0.1


@njit(cache=True)
def on_surfaces(centres, radii):
    """Which cells of each map lie on a true surface (n x GRID * GRID; centres, radii: each map's n x posts)."""
    on = np.zeros((radii.shape[0], GRID * GRID), np.bool_)
    for r in range(radii.shape[0]):
        for p in range(radii.shape[1]):
            x, y, rad = centres[r, p, 0], centres[r, p, 1], radii[r, p]
            if rad <= 0.0:
                continue
            reach = rad + SURFACE
            i0 = max(math.floor((x - reach + EXTENT) / CELL), 0)
            i1 = min(math.floor((x + reach + EXTENT) / CELL), GRID - 1)
            j0 = max(math.floor((y - reach + EXTENT) / CELL), 0)
            j1 = min(math.floor((y + reach + EXTENT) / CELL), GRID - 1)
            for i in range(i0, i1 + 1):
                dx = -EXTENT + (i + 0.5) * CELL - x
                for j in range(j0, j1 + 1):
                    dy = -EXTENT + (j + 0.5) * CELL - y
                    if dx * dx + dy * dy < reach * reach:
                        on[r, i * GRID + j] = True
    return on


@njit(cache=True)
def remember(r, now, px, py, hd, cam, blocked, angle, reading, walls, which, bearing, distance, normal, approach,
             battery_now, charging, command, with_sleep, frontier, flags, grid, looked, counts, faced, kept, surface,
             food, known, until, misses, unseen, charged, battery, regrow, growth, relight):
    """What robot r senses at a decision (now, s) put into its memory, before it decides (fast_reflex.step; the arrays
    and flags as step's): the map takes a move that fell short (blocked, the move's world angle), the sonar's echo,
    the camera's rays as range finders and the floor it stands on; the plates take a tag seen, a plate found dark or
    eaten from; the frontier's look takes the floor the camera has looked at (with frontier). px, py, hd: its pose;
    cam: the camera's heading (the body's plus its pan); command: the last decision's (its fourth column, with
    with_sleep, the wish to lie). Returns the plate it knows nearest (its index and distance, inf: none) and whether it
    was charging at the last decision."""
    cos_h, sin_h = math.cos(hd), math.sin(hd)
    cos_c, sin_c = math.cos(cam), math.sin(cam)
    has_battery = flags[1] == 1
    touched = np.empty(TOUCHED + CONE_CELLS * flags[5] + walls.shape[1] * (CAMERA_STEPS + 1), np.int64)
    old = np.empty(len(touched))
    t_count = 0
    # The surprise: a move much shorter than expected (found by the body's model in fast_reflex.step) marks what was
    # in the way.
    if blocked:
        for spread in (-0.4, 0.0, 0.4):
            k, inside = cell(px + (RADIUS + 0.05) * math.cos(angle + spread),
                             py + (RADIUS + 0.05) * math.sin(angle + spread))
            if inside:
                old[t_count] = grid[r, k]
                grid[r, k] += OCCUPIED
                touched[t_count] = k
                t_count += 1
    # The sonar: free along the ray up to the echo, occupied at it (with the cone, flags[5], across the cone);
    # without an echo nothing.
    ox, oy = px + SONAR_X * cos_h, py + SONAR_X * sin_h
    if reading[r] < SONAR_MAX - 0.1 and flags[5] == 1:
        t_count = cone(grid[r], ox, oy, cos_h, sin_h, reading[r], touched, t_count, old)
    elif reading[r] < SONAR_MAX - 0.1:
        for q in range(SONAR_STEPS):
            d = q * (CELL / 2)
            if d < reading[r] - CELL:
                k, inside = cell(ox + d * cos_h, oy + d * sin_h)
                if inside:
                    old[t_count] = grid[r, k]
                    grid[r, k] += FREE
                    touched[t_count] = k
                    t_count += 1
        k, inside = cell(ox + reading[r] * cos_h, oy + reading[r] * sin_h)
        if inside:
            old[t_count] = grid[r, k]
            grid[r, k] += OCCUPIED
            touched[t_count] = k
            t_count += 1
    # The camera as a range finder (camera_ray), along each of its rays; flags[21]: --camera-margin, in thousandths.
    ex, ey = px + CAMERA_X * cos_c, py + CAMERA_X * sin_c
    for ray in range(walls.shape[1]):
        a = cam - FIELD + ray * (2 * FIELD / max(walls.shape[1] - 1, 1))
        # With camera_near (flags[4]), a ray at the near limit (forage2d.wall_bound) says only that something is
        # that near or nearer.
        if flags[4] == 1 and walls.shape[1] == forage2d.WALL_RAYS \
                and walls[r, ray] <= forage2d.WALL_NEAR[ray] + 1e-9:
            continue
        t_count = camera_ray(grid[r], ex, ey, a, walls[r, ray], flags[21] / 1000, touched, t_count, old)
    # Where it stands is free.
    rays = t_count
    for ax, ay in ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        k, inside = cell(px + ax * (RADIUS - CELL), py + ay * (RADIUS - CELL))
        if inside:
            old[t_count] = grid[r, k]
            grid[r, k] += 2 * FREE
            touched[t_count] = k
            t_count += 1
    for q in range(t_count):
        k = touched[q]
        grid[r, k] = min(max(grid[r, k], -LIMIT), LIMIT)
        # With flags[52] (SPIDER_STICKY_WALLS) the rays' free floor leaves an obstacle one.
        if flags[52] == 1 and q < rays and old[q] > OBSTACLE and grid[r, k] <= OBSTACLE:
            stood = False
            for b in range(rays, t_count):
                stood = stood or touched[b] == k
            if not stood:
                grid[r, k] = OBSTACLE + 0.01
        # Cleaned (--clean-map, surface n x GRID * GRID, else n x 0), a cell off every true surface is never held
        # as more than unknown.
        if surface.shape[1] > 0 and grid[r, k] > 0.0 and not surface[r, k]:
            grid[r, k] = 0.0
    # The frontier found last (reach_kept) goes once the kind of a cell's evidence has changed: a cell touched
    # more than once is compared from each touch, the first of which held what the cell held before this decision.
    for q in range(t_count):
        if evidence(old[q]) != evidence(grid[r, touched[q]]):
            kept[r, :, 0] = 0.0
            break
    # The food: a tag seen is remembered with its pose; one eaten or found missing is gone for a while.
    if which[r] >= 0:
        ex, ey = px + CAMERA_X * cos_c, py + CAMERA_X * sin_c
        angle = hd + bearing[r]  # the bearing is off the body's heading
        k = min(which[r], TAG_LIMIT - 1)
        food[r, k, 0] = ex + distance[r] * math.cos(angle) + approach * normal[r, 0]
        food[r, k, 1] = ey + distance[r] * math.sin(angle) + approach * normal[r, 1]
        food[r, k, 2] = math.atan2(-normal[r, 1], -normal[r, 0])
        known[r, k] = True
        until[r, k] = 0.0
        misses[r, k] = 0.0
    nearest, best = 0, np.inf
    for k in range(TAG_LIMIT):
        d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2) if known[r, k] else 1e3
        if d < best:
            nearest, best = k, d
    # Food eaten is gone for a while, unless the world's food never runs out (a dock: flags[2] 0).
    ate = has_battery and flags[2] == 1 and battery_now[r] > battery[r] + 0.01
    there = best < 0.25 and abs(wrap(cam - food[r, nearest, 2])) < 0.3 and which[r] < 0
    # With flags[53] (--dark-lying) only lying there: a camera that sees no tag at its feet tells nothing of the
    # plate, and a teacher aiming for its centre (--teach-lie-within) found it dark before lying (experiment 248).
    there = there and (flags[53] == 0 or (with_sleep and command[r, 3] > 0))
    # The camera misses a lit tag now and then (forage2d.MISS, BLINK): the plate is found dark only once its tag
    # has gone unseen there at flags[7] decisions in a row (unseen: how many so far; issue 50).
    unseen[r] = unseen[r] + 1.0 if there else 0.0
    there = there and unseen[r] >= flags[7]
    # A dock's plate with a reserve runs out under a robot charging on it (forage2d.run's reserve). With flags[8], a
    # charge that stops while it still asks to sleep (the world gets it up only when it asks) means its plate has
    # run out: found dark, as there (issue 50); charged: whether it was charging at the last decision.
    emptied = flags[8] == 1 and with_sleep and charged[r] > 0 and charging[r] <= 0 and command[r, 3] > 0 \
        and best < 0.25
    was = charged[r]
    charged[r] = charging[r]
    if (there or emptied) and until[r, nearest] <= now:
        misses[r, nearest] += 1
    if ate:
        misses[r, nearest] = 0.0
    # With flags[15] (--keep-relight), a plate found dark while the memory already holds it dark keeps the relight
    # it expects: else every decision lying on it, facing its tag, starts that wait again, and a robot that leaves
    # a plate it waited on holds it dark for a whole wait more (experiment 121's check). A charge that stops still
    # starts the wait from its end: the plate was lit.
    if ate or emptied or (there and (flags[15] == 0 or until[r, nearest] <= now)):
        until[r, nearest] = now + regrow[r] * math.exp(min(growth[r] * misses[r, nearest], GROWTH_LIMIT))
    # With flags[51] (--know-relight), an oracle: the memory holds each plate it knows that is truly dark till its
    # true relight, so it sees it lit again at once (experiment 206: what knowing when the plates relight, each
    # refilling at its own constant rate, could save); of those lit it keeps its own hold (as after eating).
    if flags[51] == 1:
        for k in range(TAG_LIMIT):
            if known[r, k] and relight[r, k] > 0.0:
                until[r, k] = relight[r, k]
    battery[r] = battery_now[r]
    # The frontier's look (look) and, with flags[28] or flags[45] (--frontier-face, --glance), the walls the camera
    # faces (face_walls).
    if frontier:
        # flags[47] above 0 (--look-reach): the thousandths of a metre within which the brain takes the camera to read
        # the tags; its look and the walls it faces go no farther (experiment 194). Else forage2d.TAG_REACH.
        assumed = flags[47] / 1000.0 if flags[47] > 0 else np.inf
        ex, ey = px + CAMERA_X * cos_c, py + CAMERA_X * sin_c
        # flags[3]: --occlude; flags[18]: --occlude-depth, in steps of CELL / 2; flags[19]: --occlude-known;
        # flags[20]: --occlude-wall, in steps of CELL / 2. With flags[21] (--camera-margin) a camera ray that reads
        # no wall looks only as far as camera_ray takes the floor free along it. With flags[43] (--look-near) and
        # the camera's near limit (flags[4]), a ray at that limit, which says only that something is that near or
        # nearer and marks nothing in the map, looks no farther: it looked on through what stood there, which the
        # map did not hold, out to TAG_REACH, and at a doorway the next room's floor, never held free, was
        # looked at, so that with --frontier-free no frontier led there (experiment 181).
        if ((flags[21] > 0 or flags[43] == 1) and walls.shape[1] == 7) or assumed < np.inf:
            limits = np.full(7, assumed)
            for ray in range(7 if walls.shape[1] == 7 else 0):
                if flags[21] > 0 and walls[r, ray] >= forage2d.WALL_REACH - 0.01:
                    limits[ray] = min(assumed, walls[r, ray] / (1 + flags[21] / 1000) - CELL)
                elif flags[43] == 1 and flags[4] == 1 and walls[r, ray] <= forage2d.WALL_NEAR[ray] + 1e-9:
                    limits[ray] = min(assumed, walls[r, ray])
            fresh = look(grid[r], looked[r], counts[r], ex, ey, cam, flags[3] == 1, flags[18], flags[19] == 1,
                         flags[20], limits)
        else:
            fresh = look(grid[r], looked[r], counts[r], ex, ey, cam, flags[3] == 1, flags[18], flags[19] == 1,
                         flags[20])
        if fresh > 0:
            kept[r, :, 0] = 0.0
        if flags[16] >= 1 and (flags[28] == 1 or flags[45] >= 1):
            face_walls(grid[r], faced[r], ex, ey, cam, assumed)
    return nearest, best, was


@njit(cache=True, parallel=True)
def remember_all(now, pos, heading, pan, blocked, reading, walls, which, bearing, distance, normal, approach,
                 battery_now, charging, command, with_sleep, frontier, flags, grid, looked, counts, faced, kept,
                 surface, food, known, until, misses, unseen, charged, battery, regrow, growth, relight):
    """remember for every robot (MemoryMap.update); blocked: the world angle of each robot's move that fell short (NaN:
    none)."""
    for r in prange(len(pos)):
        hd = heading[r]
        cam = hd + pan[r] if pan[r] != 0.0 else hd
        stopped = not math.isnan(blocked[r])
        angle = blocked[r] if stopped else 0.0
        remember(r, now, pos[r, 0], pos[r, 1], hd, cam, stopped, angle, reading, walls, which, bearing, distance,
                 normal, approach, battery_now, charging, command, with_sleep, frontier, flags, grid, looked, counts,
                 faced, kept, surface, food, known, until, misses, unseen, charged, battery, regrow, growth, relight)


# FastReflex's flags (its __init__ says which is which); those remember reads: 1 (a decision has been made),
# 2 (food vanishes), 3, 18, 19, 20 (the look's occlusion), 4 (the camera's near limit), 5 (the sonar's cone), 7 (the
# decisions a plate's tag goes unseen before it is found dark), 8 (dark once emptied), 15 (keep the relight), 16 (the
# frontier along the way), 21 (the camera's margin), 28, 45 (the walls faced), 43 (look near), 47 (look reach),
# 51 (the relight known), 52 (sticky walls), 53 (dark only lying); the way reads 54 (its sight, WAY_SIGHT).
FLAGS = 55


class MemoryMap:
    """The memory of n robots (one row of each array a robot), with the queries the brain's others read: pose,
    occupancy, free, occupied, path, frontier, mats and grid. FastReflex passes its own flags (the arrays are then
    the ones its step reads and writes); alone, the map's settings are its arguments (see FastReflex for each) and
    update takes the senses."""

    def __init__(self, n, flags=None, frontier=True, faced=False, regrow=None, growth=None, map_forget=None,
                 walls=False, clean=False, cone=False, dark_after=1, emptied=False, keep_relight=False,
                 camera_margin=0.0, know_relight=False, dark_lying=False, sticky=None, sight=None):
        if flags is None:
            flags = np.zeros(FLAGS, np.int64)
            flags[2], flags[5], flags[7], flags[8] = 1, int(cone), max(int(dark_after), 1), int(emptied)
            flags[15], flags[21], flags[51] = int(keep_relight), round(1000 * camera_margin), int(know_relight)
            flags[52], flags[53] = int(STICKY_WALLS if sticky is None else sticky), int(dark_lying)
            flags[54] = int(WAY_SIGHT if sight is None else sight)
        self.n, self.flags, self.frontier = n, flags, frontier
        self.cells, self.looked = np.zeros((n, GRID * GRID)), np.zeros((n, GRID * GRID))
        self.counts = np.zeros((n, BLOCKS * BLOCKS))
        self.faced = np.zeros((n, GRID * GRID if faced else 0), np.uint8)
        # Each robot's last frontier found (reach_kept), kept while nothing reach reads changes: whoever writes the
        # maps (cells, looked, counts) between decisions clears it (kept[:] = 0).
        self.kept = np.zeros((n, 2, 5))
        self.food, self.known = np.zeros((n, TAG_LIMIT, 3)), np.zeros((n, TAG_LIMIT), bool)
        self.until, self.misses = np.zeros((n, TAG_LIMIT)), np.zeros((n, TAG_LIMIT))
        self.unseen, self.charged, self.battery = np.zeros(n), np.zeros(n), np.zeros(n)
        self.regrow = np.full(n, 60 * math.log1p(math.exp(0.0))) if regrow is None else regrow
        self.growth = np.zeros(n) if growth is None else growth
        self.surface = np.zeros((n, 0), np.bool_)
        self.map_forget, self.forgot = map_forget, -np.inf
        self.true_walls, self.clean = walls, clean
        self.pose_fix = None
        self.mat_slam = None
        self.smooth, self.flow = None, EnergyFlow(n)
        self.pos, self.heading, self.now = np.zeros((n, 2)), np.zeros(n), 0.0

    def prepare(self, o):
        """What comes before remember at a decision: the pose mended (SPIDER_POSE_FIX; returns the senses with it),
        a dark mat seen marked again, the truths given at the first decision (--know-walls, --clean-map, the tags
        known from the start) and the map faded (map_forget); with a noisy voltage the battery smoothed (SMOOTH), and
        with the contact signal for "charging" (forage2d.STOCK_UNSEEN) the contact where energy comes in (EnergyFlow)."""
        raw = np.asarray(o["battery"], float).copy()
        if POSE_FIX:
            if self.pose_fix is None:
                from spider.pose_fix import PoseFix
                self.pose_fix = PoseFix(self.n, shift=POSE_FIX in (2, 7), anchor=POSE_FIX in (3, 6),
                                        kalman=POSE_FIX in (4, 6, 7), still=POSE_FIX == 5,
                                        kinds=POSE_FIX == 8, scale=POSE_FIX == 9)
            o = self.pose_fix(o, self)
        if "mat_which" in o and not MAT_SLAM:
            self.remark(o)
        if not self.flags[1] and self.true_walls:
            truth = truth_of(o, "--know-walls")
            know_walls(self.cells, np.ascontiguousarray(truth["centres"], float),
                       np.ascontiguousarray(truth["radii"], float))
        if not self.flags[1] and self.clean:
            truth = truth_of(o, "--clean-map")
            self.surface = on_surfaces(np.ascontiguousarray(truth["centres"], float),
                                       np.ascontiguousarray(truth["radii"], float))
        if not self.flags[1] and "known" in o:
            # The tags it knows from the start (forage2d.run's known): their plates, as if it had just seen them.
            truth, known = truth_of(o, "--know-chargers"), np.asarray(o["known"], bool)
            for t in range(known.shape[1]):
                k, rows = min(t, TAG_LIMIT - 1), known[:, t]
                self.food[rows, k, :2] = truth["dock"][rows, t]
                self.food[rows, k, 2] = np.arctan2(-truth["normals"][rows, t, 1], -truth["normals"][rows, t, 0])
                self.known[rows, k] = True
        self.flags[2] = o.get("vanishes", True)
        self.flags[4] = o.get("walls_near", False)
        if MAT_SLAM:
            # The position and the plates' marks estimated together (spider/mat_slam.py, Plan item 30), after the
            # heading's fix, whose spread it takes.
            if self.mat_slam is None:
                from spider.mat_slam import MatSlam
                self.mat_slam = MatSlam(self.n, TAG_LIMIT)
            fix = self.pose_fix
            o = self.mat_slam(o, self, np.sqrt(fix.p[:, 0, 0]) if fix is not None and fix.kalman else None)
        if forage2d.VOLTAGE_NOISE:
            o = dict(o)
            battery = np.asarray(o["battery"], float)
            self.smooth = battery.copy() if self.smooth is None else \
                self.smooth + (battery - self.smooth) * (world2d.DECIDE / SMOOTH)
            o["battery"] = self.smooth.copy()
        if forage2d.STOCK_UNSEEN and "charging" in o:
            # After the mat filter, which takes the contact's start for lying on a mat.
            o = dict(o)
            o["charging"] = self.flow(float(o["time"]), raw, o["charging"])
        if self.map_forget is not None:
            self.forget(float(o["time"]))
        self.now = float(o["time"])
        self.pos, self.heading = np.array(o["pos"], float), np.array(o["heading"], float)
        return o

    def forget(self, now):
        """With map_forget, every cell fades toward unknown, at most every FORGET_EVERY s."""
        if now < self.forgot or not np.isfinite(self.forgot):
            self.forgot = now
        elif now - self.forgot >= FORGET_EVERY:
            self.cells *= math.exp(-(now - self.forgot) / self.map_forget)
            self.kept[:, :, 0] = 0.0
            self.forgot = now

    def remark(self, o):
        """A dark mat seen (forage2d.MATS_DARK): a plate it knows is marked again where it is seen, as remember marks a
        lit one, its state kept."""
        which = np.asarray(o["mat_which"], np.int64)
        pos, heading = np.asarray(o["pos"], float), np.asarray(o["heading"], float)
        for r in np.flatnonzero(which >= 0):
            k = min(which[r], TAG_LIMIT - 1)
            if not self.known[r, k]:
                continue
            eye = pos[r] + CAMERA_X * np.array([math.cos(heading[r]), math.sin(heading[r])])
            angle = heading[r] + o["mat_bearing"][r]
            self.food[r, k, :2] = eye + o["mat_distance"][r] * np.array([math.cos(angle), math.sin(angle)])

    def relight(self, o):
        """The plates' true relight times (--know-relight's oracle, flags[51]; else n x 0)."""
        if self.flags[51] != 1:
            return np.zeros((self.n, 0))
        truth = np.asarray(truth_of(o, "--know-relight")["relight"], float)
        relight = np.zeros((self.n, TAG_LIMIT))
        relight[:, :min(truth.shape[1], TAG_LIMIT)] = truth[:, :TAG_LIMIT]
        return relight

    def update(self, o):
        """One decision's senses (forage2d.run's observation: time, pos, heading, reading, battery, seen, bearing,
        distance, which, normal; optionally pan, walls, asleep, charging, dock_out, and lying, the wish to lie at the
        last decision, and blocked, the world angle of a move that fell short, NaN: none) put into the memory, as
        fast_reflex.step does before it decides."""
        o = self.prepare(o)
        n = self.n
        f = lambda key, kind=float: np.ascontiguousarray(o[key], kind)
        get = lambda key, shape: f(key) if key in o else np.zeros(shape)
        with_sleep = "lying" in o or "asleep" in o
        command = np.zeros((n, 4))
        command[:, 3] = get("lying", n)
        remember_all(self.now, np.ascontiguousarray(self.pos), np.ascontiguousarray(self.heading), get("pan", n),
                     f("blocked") if "blocked" in o else np.full(n, np.nan), f("reading"), get("walls", (n, 0)),
                     f("which", np.int64), f("bearing"), f("distance"), f("normal"), float(o.get("dock_out", APPROACH)),
                     f("battery"), get("charging", n), command, with_sleep, self.frontier, self.flags, self.cells,
                     self.looked, self.counts, self.faced, self.kept, self.surface, self.food, self.known, self.until,
                     self.misses, self.unseen, self.charged, self.battery, self.regrow, self.growth, self.relight(o))
        self.flags[1] = 1

    def pose(self, r=None):
        """The pose the memory last took (mended, with SPIDER_POSE_FIX): positions, headings and the heading's
        uncertainty (its sd, rad, where the fix's Kalman filter keeps one; else None). r: one robot's."""
        fix = self.pose_fix
        spread = np.sqrt(fix.p[:, 0, 0]) if fix is not None and fix.kalman else None
        if r is None:
            return self.pos.copy(), self.heading.copy(), spread
        return self.pos[r].copy(), float(self.heading[r]), None if spread is None else float(spread[r])

    def occupancy(self, x, y, r=0):
        """The map's evidence at (x, y) (log-odds: below 0 free, 0 unknown, above OBSTACLE an obstacle; NaN: off the
        map)."""
        k, inside = cell(x, y)
        return float(self.cells[r, k]) if inside else math.nan

    def free(self, x, y, r=0):
        return self.occupancy(x, y, r) < 0.0

    def occupied(self, x, y, r=0):
        """Whether the map holds (x, y) as an obstacle, as the way does (above OBSTACLE)."""
        return self.occupancy(x, y, r) > OBSTACLE

    def path(self, goal, start=None, r=0, wall=0.0, margin=INFLATE, unknown=1.0):
        """path over robot r's map from start (its pose) to goal: the way's length (m), the direction (world radians)
        of its first steps and how many of its cells are obstacles."""
        x, y = self.pos[r] if start is None else start
        return path(self.cells[r], float(x), float(y), float(goal[0]), float(goal[1]), float(wall), margin,
                    float(unknown), self.flags[54] == 1)

    def frontier(self, r=0, turn=0.0, margin=INFLATE, unknown=1.0, free=False, border=False):
        """The frontier the teacher walks to (reach, without viewpoints, from robot r's pose): the centre of the cell
        (x, y), or None if none can be reached. It leaves the frontier step keeps (kept) alone."""
        found = reach(self.cells[r], self.looked[r], self.counts[r], float(self.pos[r, 0]), float(self.pos[r, 1]),
                      float(self.heading[r]), float(turn), margin, float(unknown), free, border=border)
        if found < 0:
            return None
        return (found // GRID + 0.5) * CELL - EXTENT, (found % GRID + 0.5) * CELL - EXTENT

    def mats(self, r=0):
        """The plates robot r knows: which tag, where (x, y: where it lies on it), facing (world radians, its tag's
        wall), until (s, when the memory expects it to relight; at most now: lit), lit and misses."""
        return [{"which": k, "x": float(self.food[r, k, 0]), "y": float(self.food[r, k, 1]),
                 "facing": float(self.food[r, k, 2]), "until": float(self.until[r, k]),
                 "lit": bool(self.until[r, k] <= self.now), "misses": float(self.misses[r, k])}
                for k in np.flatnonzero(self.known[r])]

    def grid(self, r=0):
        """Robot r's map as GRID x GRID (a view): cell (i, j) spans x from -EXTENT + i * CELL, y from -EXTENT + j *
        CELL."""
        return self.cells[r].reshape(GRID, GRID)
