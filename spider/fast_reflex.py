"""
The reflex with memory (planner2d.Reflex) compiled with numba, for the CPU: the same memory, frontier, forgetting and
network, robot by robot in one loop (in parallel threads) instead of a few hundred small torch calls a decision, which
were most of a generation's time. It computes in float64 where the torch code is float32, so tracks agree until a
rounding difference first tips a decision: on 256 seeds of the changing world 88 % of memory1's episodes (70 % of a
frontier brain's) score exactly the same, and the mean fitness differs by 0.5 ± 0.7 (1.1 ± 0.9), within the noise.
planner2d.make_reflex picks it on the CPU when numba is installed.
"""
import heapq
import math
import os

import numpy as np
from numba import njit, prange

from spider import forage2d, planner2d, world2d
from spider.planner2d import (APPROACH, BLOCK, BLOCKED, CELL, EXTENT, FREE, GRID, GROWTH_LIMIT, KNOWN_SCALE, LIMIT,
                              MEMBERS, NEAR_SCALE, NOTICE, OBSTACLE, OCCUPIED, PATH_INPUTS, PRIOR, RADIUS, SONAR_MAX,
                              SONAR_X, TAG_LIMIT, UNLOOKED)

CAMERA_X, FIELD, REACH, SLANT = forage2d.CAMERA_X, forage2d.FIELD, forage2d.REACH, forage2d.SLANT
AMBIENT, HOT = forage2d.AMBIENT, forage2d.HOT
# SPIDER_POSE_FIX=1: the brain mends the dead-reckoned pose it is told by the walls' axes (spider/pose_fix.py; exp217);
# 2: and the position by matching its rays' ends to the ones it saw before; 3: the heading by the walls and the position
# by the plates' marks, as it starts to charge on one; 4: the heading by the walls through a Kalman filter;
# 5: the walls read, nothing mended (a control); 6: 4 and 3's marks (exp221); 7: 4 and 2's position (exp222);
# 8: 4 with a bias for each kind of walking (exp224); 9: 4 with the gyro's turn scale (exp228).
POSE_FIX = int(os.environ.get("SPIDER_POSE_FIX") or 0)
# SPIDER_STICKY_WALLS: a ray's free floor never takes a cell held as an obstacle below OBSTACLE; only the body standing
# on it does (exp222: with a drifting told position the rays wear the walls drawn before away and reopen the frontier).
STICKY_WALLS = bool(os.environ.get("SPIDER_STICKY_WALLS"))
# With map_forget the map fades at most this often (s), all its cells at once.
FORGET_EVERY = 60.0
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


@njit(cache=True)
def path(g, px, py, tx, ty, wall, r, unknown=1.0):
    """A shortest way over the map g (one robot's grid) from (px, py) to (tx, ty) by A*: its length (m), the
    direction (world radians) of its first steps and how many of its cells are obstacles themselves, not only near
    one (more than zero: the map holds the target as cut off). wall: the wall cost (0: none, as a near cell). r: how
    many cells round an obstacle are near it (INFLATE). unknown: what a step into a cell the map holds no evidence of
    costs, in free steps (at least 1, or A*'s guess of the rest overshoots)."""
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
                if known[v] < 0:
                    known[v] = 1 if blocked(g, vi, vj, r) else 0
                price = (unknown if g[v] == 0.0 else 1.0) + PENALTY * known[v]
                if wall > 0.0 and g[v] > OBSTACLE:
                    price += wall * (min(g[v], LIMIT) - OBSTACLE) / (LIMIT - OBSTACLE)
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
        if clear(g, px, py, x, y, r):
            at = v
            break
    x, y = (at // GRID + 0.5) * CELL - EXTENT, (at % GRID + 0.5) * CELL - EXTENT
    return length, math.atan2(y - py, x - px), crossed


@njit(cache=True, inline="always")
def path_inputs(g, px, py, heading, tx, ty, has, x, at, wall, r, unknown):
    """The reflex's PATH_INPUTS into x from at: which way its way's first steps go (sin, cos) and how long it is."""
    if has:
        length, direction, _ = path(g, px, py, tx, ty, wall, r, unknown)
        x[at], x[at + 1] = math.sin(direction - heading), math.cos(direction - heading)
        x[at + 2] = min(length, 4.0) / 4
    else:
        x[at], x[at + 1], x[at + 2] = 0.0, 0.0, 0.0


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


# The glance (--glance, experiment 190): standing where it is, the robot turns on the spot to face a wall its camera has
# not faced. Experiment 189 counted the deaths with a plate's tag passed by in which the robot had stood where a turn
# on the spot would have read it (spider.deaths' placed). GLANCE_RAYS camera directions, 360 degrees round in order of
# the turn to them, the eye turned with the robot; the way's target is GLANCE_AT (m) along the one chosen, so that the
# way's inputs say which way to turn.
GLANCE_RAYS = 72
GLANCE_AT = 0.3
# With a pan (FastReflex's pan), the camera looks ahead within PAN_NEAR (m) of a plate the memory knows: making for
# it, lying on it or finding it dark (step's tag unseen there), the robot faces the plate's tag.
PAN_NEAR = 1.0


@njit(cache=True)
def glance(g, faced, px, py, hd, reach=np.inf):
    """The turn (rad, the least of all) after which the camera, from the robot at (px, py), faces a wall's side not
    faced (see FACE_RAYS): GLANCE_RAYS directions, each ray from the eye turned with the robot over the map g to the
    first cell it holds as an obstacle within forage2d.TAG_REACH (and short of reach, --look-reach), that cell with an
    obstacle next to it along the wall (a wall, not a speck, as unfaced_wall's), the side the ray meets at most SLANT
    off its normal and the cell before it no obstacle (mark_faced's rule). Such a side within FIELD/2 of the heading hd
    (the middle of the camera's field), which face_walls has not marked faced, it gives up (marks faced), as a
    viewpoint's (see step). inf: none."""
    least = math.cos(SLANT)
    for q in range(GLANCE_RAYS):
        turn = ((q + 1) // 2) * (2 * math.pi / GLANCE_RAYS) * (1 if q % 2 == 1 else -1)
        a = hd + turn
        ca, sa = math.cos(a), math.sin(a)
        ex, ey = px + CAMERA_X * ca, py + CAMERA_X * sa
        for s in range(CAMERA_STEPS):
            d = s * (CELL / 2)
            if d >= reach:
                break
            k, inside = cell(ex + d * ca, ey + d * sa)
            if not inside:
                break
            if g[k] > OBSTACLE:
                i, j = k // GRID, k % GRID
                for side in range(4 if s > 0 else 0):
                    if ca * SIDE_I[side] + sa * SIDE_J[side] > least and faced[k] & (1 << side) == 0 \
                            and not obstacle(g, i - SIDE_I[side], j - SIDE_J[side]) \
                            and (obstacle(g, i + SIDE_J[side], j + SIDE_I[side])
                                 or obstacle(g, i - SIDE_J[side], j - SIDE_I[side])):
                        if abs(turn) < FIELD / 2:
                            faced[k] |= 1 << side
                        else:
                            return turn
                break
    return np.inf


@njit(cache=True, parallel=True)
def paths(grid, pos, heading, goal, has):
    """path_inputs for every robot (for planner2d.Reflex)."""
    out = np.zeros((len(pos), PATH_INPUTS))
    for r in prange(len(pos)):
        path_inputs(grid[r], pos[r, 0], pos[r, 1], heading[r], goal[r, 0], goal[r, 1], has[r], out[r], 0, 0.0,
                    INFLATE, 1.0)
    return out


# The hand-written baseline (experiment 8): the same memory, frontier and way read by rules instead of a network. Its
# planner2d.RULES numbers, tuned by the same search as the network's weights, are raw: rules() maps zeros to sensible
# values.


HOME = 0.15
# The hand rules approach a tag squarely: from a point this far (m) out along its wall's normal (0: straight; experiment 48).
PREDOCK = 0.4


@njit(cache=True, inline="always")
def sigmoid(v):
    return 1 / (1 + math.exp(-v))


@njit(cache=True)
def rules(rule):
    """The rules' settings from the raw numbers: below what battery it is hungry, the turn's gain, the walking speed,
    how far off the way it still walks, how near the approach counts as there, how near the tag it stands to eat, how
    near an echo makes it back off, the sideways push from the map's danger, above what heat it rests, the turn while it scans,
    whether it explores when not hungry, and below what battery it ignores the heat."""
    return (sigmoid(rule[0] + 0.4), 2 * math.exp(rule[1]), sigmoid(rule[2] + 1), 0.8 * math.exp(rule[3]),
            0.25 * math.exp(rule[4]), 0.5 * sigmoid(rule[5] + 2), 0.35 * math.exp(rule[6]), 0.5 * math.exp(rule[7]),
            sigmoid(rule[8] + 1.5), math.tanh(rule[9] + 0.5), rule[10] + 0.5 > 0, sigmoid(rule[11] - 1.5))


@njit(cache=True)
def hand(g, px, py, hd, x, food_x, food_y, food_face, best, any_food, frontier_x, frontier_y, has_frontier, rule, out,
         wall, margin, unknown):
    """The baseline's command (turn, forward, sideways) into out: eat what is in reach; rest when hot; when hungry go
    the way to the nearest food not gone; otherwise (or knowing of none) go the way to the nearest frontier; when hungry
    with nowhere to go, turn and look at home (where it started: free, and away from the walls); otherwise rest there
    (going back when the gait's drift has taken it off). Returns whether it gives up on the frontier it went for: the
    map holds it as cut off (as the blocks behind the arena's walls, which the camera never looks at), it is there,
    or an echo is too near (a block in a corner). wall, margin, unknown: the way's wall cost, margin and unknown cost
    (see path's wall, r, unknown)."""
    hungry, gain, speed, align, arrive, stop, near, push, hot, scan, explore, critical = rules(rule)
    out[0], out[1], out[2] = 0.0, 0.0, 0.0
    battery, heat, seen = x[2], x[3], x[5]
    if seen > 0 and x[7] * REACH < stop and best < arrive + CELL:
        return False
    if heat >= hot and battery > critical:
        return False
    starving = battery < hungry
    exploring = False
    home = math.sqrt(px * px + py * py) < HOME
    if starving and any_food > 0:
        if best < arrive:
            out[0] = max(-1.0, min(1.0, gain * wrap(food_face - hd)))
            return False
        tx, ty = food_x, food_y
        # Square on to the plate: first to a point PREDOCK further out along the wall's normal, then straight in.
        ux, uy = math.cos(food_face), math.sin(food_face)
        rx, ry = px - food_x, py - food_y
        if PREDOCK > 0 and abs(rx * uy - ry * ux) > arrive and best < 2 * PREDOCK + 0.5:
            tx, ty = food_x - PREDOCK * ux, food_y - PREDOCK * uy
    elif has_frontier and (starving or explore):
        tx, ty = frontier_x, frontier_y
        exploring = True
    elif home:
        if starving:
            out[0] = scan
        return False
    else:
        tx, ty = 0.0, 0.0
    length, direction, crossed = path(g, px, py, tx, ty, wall, margin, unknown)
    if exploring and (crossed > 0 or length < 2 * RADIUS or x[1] * SONAR_MAX < near):
        if x[1] * SONAR_MAX < near:
            out[1] = -0.5 * speed
        else:
            out[0] = scan
        return True
    off = wrap(direction - hd)
    out[0] = max(-1.0, min(1.0, gain * off))
    if abs(off) < align:
        out[1] = speed * math.cos(off)
    if x[1] * SONAR_MAX < near:
        out[1] = -0.5 * speed
    out[2] = max(-1.0, min(1.0, push * (x[16] - x[14])))
    return False


# The digest teacher (issue 42): rules that read only the network's inputs (the senses and the map's digests: danger,
# frontier, way, the plate's pose and the sleep) and a little state of their own, so that a pupil can copy them
# decision by decision. Its state (TUTOR numbers a robot): decisions lying down, the remembered plate's distance at the
# last decision, whether it has ever known a plate, the battery above which it explores rather than waits (above 1:
# never; --teach-explore), the plates its memory knows (lit or dark; written by step before each decision: the
# network's input if it has planner2d.KNOWN_INPUTS, else read from the memory) and how many it must know to stop
# exploring (--teach-explore-until; inf: never stops); a second such battery and number, to explore fed too
# (--teach-explore-fed; experiment 120); the battery above which it waits on a plate for it to relight (above 1: never;
# --teach-wait), whether its plate has charged it since it lay down and whether it was charging at the last decision;
# for how many decisions after a charge stops it holds its call to get up made then (--teach-hold-rise; experiment 131)
# and how many of those are left; the battery below which, lying on a plate, it gets up for no plate held lit FAR or
# farther (below 0: never; --teach-stay; experiment 143) and whether it has lain on a plate since it lay down;
# whether the senses hid every plate held dark, as its battery lasts the wait at none (written by step before each
# decision; --dark-lasts; experiment 152); and the battery above which it waits on a plate for it to relight when the
# plate it would get up for lies 4 m or farther along its way (--teach-wait-far; experiment 183); and how near (m) the
# centre it believes a plate's it must be to lie down on it (ON_PLATE, or --teach-lie-within; experiment 248).
TUTOR = 18
NEVER = 2.0
# The plate's distance sensed (x[9], a quarter of the metres) at its most: 4 m or farther, how far unknown.
FAR = 1.0
FORWARD, SIDE, TURN, DECIDE = world2d.FORWARD, world2d.SIDE, world2d.TURN, world2d.DECIDE
# It lies down within ON_PLATE (m) of a plate's centre facing its tag within FACE_OK (rad; the memory then counts the
# plate gone when it goes dark under it); nearer than NEAR_DOCK (m) it slides straight on (oracle.NEAR) turning to face
# the tag. It makes for no point out along the plate's normal first (as the oracle's predock): in experiment 93 that
# point, sometimes at an obstacle, trapped it there and lowered the score.
ON_PLATE = 0.1
FACE_OK = 0.25
NEAR_DOCK = 0.4
# Turning more than TURN_FIRST (rad) it turns on the spot first (oracle.TURN_FIRST); an echo nearer than TOO_NEAR (m)
# ahead, it backs off; the map's danger at its sides pushes it sideways by PUSH.
TURN_FIRST = 0.6
TOO_NEAR = 0.3
PUSH = 0.5
# Its plate gone from the memory within FOUND_DARK (m): it has found that plate dark.
FOUND_DARK = 0.5
# Lain down, it judges by charging only after SETTLE decisions (charging starts forage2d.SIT after it lies down).
SETTLE = 4


@njit(cache=True)
def head(err, x, out):
    """Walks towards err (rad off the heading): turning on the spot first if far off, backing off an echo too near,
    pushed sideways by the map's danger at its sides."""
    out[0] = max(-1.0, min(1.0, err / (TURN * DECIDE)))
    out[1] = max(0.0, math.cos(err)) if abs(err) < TURN_FIRST else 0.0
    out[2] = max(-1.0, min(1.0, math.sin(err) * FORWARD / SIDE)) if abs(err) < 1.0 else 0.0
    if x[1] * SONAR_MAX < TOO_NEAR:
        out[1] = -0.5
    out[2] = max(-1.0, min(1.0, out[2] + PUSH * (x[16] - x[14])))


@njit(cache=True)
def teach(x, at_path, at_sleep, state, out):
    """The digest teacher's command (turn, forward, sideways, sleep) into out, from the network's inputs x and its own
    state (TUTOR numbers, kept from decision to decision). It harvests as the oracles do under the energy score: asleep,
    it sleeps on while charging, and when not (its plate dark, or none under it) gets up only for a plate its memory
    holds lit elsewhere. Awake, it goes to the plate its memory holds lit (along the way, then straight on, turning to
    face its tag) and lies down on it; that plate gone from the memory as it got there (found dark), or every plate it
    knows gone, it lies down and waits; knowing none, it explores (the way then leads to the frontier). With its
    battery above state[3] (an explorer, --teach-explore) it explores rather than waits whenever no plate it knows is
    lit and a frontier is left and it knows fewer than state[5] plates, and gets up from a plate that has stopped
    charging it to do so; so too with its battery above state[6] while it knows fewer than state[7]
    (--teach-explore-fed: exploring fed once the first rule has stopped). With its battery above state[8]
    (--teach-wait), asleep on a plate that has charged it since it lay down, it gets up (to eat elsewhere or explore)
    only as a charge stops; else it waits there for the plate to relight, as the pupil of experiment 113 learnt to
    (experiment 117's traces); with the plate it would get up for 4 m or farther along its way (the way's length
    sensed at its cap) it waits only above state[16] (--teach-wait-far), so as to set out with the battery a long walk
    needs (experiment 181's deaths walking from a dark plate woken at 0.3). With state[11] (--teach-hold-rise) it holds
    that call to get up, made as a charge stops,
    for that many decisions more while the robot lies: driving, it acts the same (the robot gets up for two decisions,
    its commands not obeyed), but those decisions are taught as the stop is, not as a wait, and a pupil that lay on a
    little past the stop is told to get up (experiment 131). With its battery below state[13] (--teach-stay), asleep
    and not charging, having lain on a plate since it lay down, it does not get up for a plate held lit FAR or farther:
    it waits for its own to relight, which it does within the memory's wait, rather than set out with too little
    battery for a walk it cannot tell the length of (experiment 142's deaths). With state[15] (--dark-lasts: the senses
    hid every plate held dark, its battery lasting the wait at none) it explores at any battery while a frontier is
    left, rather than lie down to die waiting (experiment 152)."""
    out[0], out[1], out[2], out[3] = 0.0, 0.0, 0.0, -1.0
    food = x[8] > 0
    roam = not food and x[17] > 0 and ((x[2] > state[3] and state[4] < state[5]) or
                                       (x[2] > state[6] and state[4] < state[7]) or state[15] > 0)
    dist = 4.0 * x[9]
    last = state[1]
    state[1] = dist if food else np.inf
    if food:
        state[2] = 1.0
    if x[at_sleep] > 0:
        state[0] += 1
        charging = x[at_sleep + 1] > 0
        stopped = state[10] > 0 and not charging
        state[10] = 1.0 if charging else 0.0
        if charging:
            state[9], state[12] = 1.0, 0.0
        held = state[12] > 0
        state[12] = max(state[12] - 1.0, 0.0)
        far = food and x[at_path + 2] >= FAR
        wait = state[9] > 0 and not stopped and not held and x[2] > (state[16] if far else state[8])
        if food and dist < state[17]:
            state[14] = 1.0
        stay = state[14] > 0 and not charging and food and x[9] >= FAR and x[2] < state[13]
        if charging or state[0] < SETTLE or (not food and not roam) or (food and dist < state[17]) or wait or stay:
            out[3] = 1.0
        elif stopped:
            state[12] = state[11]
        return
    state[0], state[9], state[10], state[12], state[14] = 0.0, 0.0, 0.0, 0.0, 0.0
    if food:
        face = math.pi * x[12]
        if dist < state[17] and abs(face) < FACE_OK:
            out[3] = 1.0
            return
        if dist < NEAR_DOCK:
            # The plate's centre ahead and to the left (m), in the robot's frame.
            f, l = dist * x[11], dist * x[10]
            ahead, side = f / (FORWARD * DECIDE), l / (SIDE * DECIDE)
            scale = max(1.0, abs(ahead), abs(side))
            out[0] = max(-1.0, min(1.0, face / (TURN * DECIDE)))
            out[1], out[2] = ahead / scale, side / scale
        else:
            head(math.atan2(x[at_path], x[at_path + 1]), x, out)
        return
    if not roam and (last < FOUND_DARK or state[2] > 0 or x[17] <= 0):
        out[3] = 1.0
        return
    head(math.atan2(x[at_path], x[at_path + 1]), x, out)


def tutor_state(n, explore=None, until=None, fed=None, fed_until=None, wait=None, hold=0, stay=None, wait_far=None,
                lie_within=None):
    """The digest teachers' state (n x TUTOR, see teach) as an episode starts; None: never, or never stops (wait_far:
    as wait; lie_within: ON_PLATE)."""
    state = np.zeros((n, TUTOR))
    # No plate remembered at the start: else, knowing none, it takes itself for one just found dark and waits.
    state[:, 1] = np.inf
    state[:, 3] = NEVER if explore is None else explore
    state[:, 5] = np.inf if until is None else until
    state[:, 6] = NEVER if fed is None else fed
    state[:, 7] = np.inf if fed_until is None else fed_until
    state[:, 8] = NEVER if wait is None else wait
    state[:, 11] = hold
    state[:, 13] = -NEVER if stay is None else stay
    state[:, 16] = state[:, 8] if wait_far is None else wait_far
    state[:, 17] = ON_PLATE if lie_within is None else lie_within
    return state


@njit(cache=True, inline="always")
def heat_level(temperature):
    return (temperature - AMBIENT) / (HOT - AMBIENT)


@njit(cache=True, fastmath=True)
def model_move(x, w1, b1, w2, b2, w3, b3, x_mean, x_std, y_mean, y_std):
    """The ensemble's mean move (forward, left, turn) for one input."""
    hidden = w1.shape[2]
    move = np.zeros(3)
    z = (x - x_mean) / x_std
    a = np.empty(hidden)
    b = np.empty(hidden)
    for k in range(MEMBERS):
        for o in range(hidden):
            a[o] = b1[k, o]
        for i in range(len(z)):
            for o in range(hidden):
                a[o] += z[i] * w1[k, i, o]
        for o in range(hidden):
            a[o] = math.tanh(a[o])
            b[o] = b2[k, o]
        for i in range(hidden):
            for o in range(hidden):
                b[o] += a[i] * w2[k, i, o]
        for o in range(hidden):
            b[o] = math.tanh(b[o])
        for o in range(3):
            s = b3[k, o]
            for i in range(hidden):
                s += b[i] * w3[k, i, o]
            move[o] += (s * y_std[o] + y_mean[o]) / MEMBERS
    return move


# What a robot's way goes for (step's aim): nothing, the nearest plate it holds lit, the nearest it holds dark (hungry;
# with --dark-relight the cheapest to wait for), the frontier, the nearest plate held dark that may have relit
# (--dark-early), a wall to turn to (--glance), or the plate held dark of a last walk (--dark-last).
AIM_NONE, AIM_PLATE, AIM_DARK, AIM_FRONTIER, AIM_EARLY, AIM_GLANCE, AIM_LAST = 0, 1, 2, 3, 4, 5, 6
AIMS = ("none", "plate", "dark", "frontier", "early", "glance", "last")  # their names (planner2d.write_trace)
# The seconds a metre as the crow flies takes the robot to walk to a plate, turns and detours included: the median of
# 198 such walks in experiment 142's films was 8.1, quartiles 7.5 and 9.0 (spider.walk_cost; --dark-relight, see step).
PACE = 8.0
# What such a metre costs the battery, in seconds of lying (forage2d.LYING_DRAIN): the median of those walks was 50.2,
# quartiles 46.1 and 55.9 (spider.walk_cost; --dark-reserve, --lit-afford, see step).
WALK = 50.0


@njit(cache=True, parallel=True)
def step(now, pos, heading, temperature, overheated, reading, battery_now, seen, bearing, distance, which, normal,
         alive, grid, looked, counts, food, known, until, misses, unseen, charged, regrow, growth, gain_sums, previous,
         h, last_pos, last_heading, expected, battery, flags, w_in, w_out, frontier, with_path, rule_set, w1, b1, w2,
         b2, w3, b3, x_mean, x_std, y_mean, y_std, command, pupil, lead, taught, sensed, approach, with_near,
         with_sleep, asleep, charging, walls, noise, tutor, surface, goal, since, aim, faced, explored, renew, kept,
         pan, relight):
    """One decision of every robot: remembers what it senses, then gives its command (into command). With pupil, both
    the rules (rule_set) and the network decide: the rules' command goes into taught, the network's inputs into
    sensed, and a robot obeys the rules where lead, else the network. A pupil with no rules (rule_set n x 0) has its
    teacher's commands put in taught before the call, and obeys them where lead; or, with tutor (n x TUTOR, else n x
    0: the digest teacher's state, see teach), the digest teacher's. approach: how far (m) out from a tag
    its food (the dock's plate) is. with_near: it also senses the plate near it (planner2d.NEAR_INPUTS). with_sleep: it
    also senses whether it is asleep and charging, and its fourth output asks to sleep (planner2d.SLEEP_INPUTS); while
    asleep its walking commands are not obeyed, so it expects them to do nothing. noise (n x outputs) is added to the
    network's outputs before their tanh (a learner's exploration, spider/ppo.py; zero otherwise). surface (n x
    GRID * GRID, else n x 0): which cells lie on a true surface, with --clean-map (on_surfaces). goal (n x 2) takes
    the frontier each robot went for (NaN: none; spider.map_diag). since (n): whether its plate has charged it since
    it lay down, kept from decision to decision (with flags[17] its last input). aim (n x 3) takes where each robot's
    way goes and why (AIM_*; NaN: nowhere): the way input's target, which the digest teacher follows (planner2d film's
    --trace). faced (n x GRID * GRID with flags[28] or flags[45], else n x 0): the sides of the map's obstacles each
    robot has faced (see FACE_RAYS). explored (n x 3): with flags[31] (--explore-patience), the metres each robot has
    walked for the frontier since its memory last learnt a plate, and how many plates it knew at the last decision;
    with flags[45] (--glance), the metres it has walked since its last sweep of glances ended (inf: none yet). renew
    (n x 3): with flags[36] at least 0 (--frontier-renew), how many plates each robot's flat has, as its owner would
    tell it, when (s) it last forgot the floor it had looked at (-inf: never), and whether the frontier it has since
    is still left (1) or not (0). kept (n x 2 x 5): each robot's last frontier found (reach_kept). pan (n): the
    camera's turn off the body's heading as it looked (forage2d.PAN_LIMIT): the camera's rays, its look, the walls
    it faces and a tag's absence at a plate go by it, while bearing is off the body's heading. relight (n x TAG_LIMIT
    with flags[51], else n x 0): when (s) each plate truly relights, 0 if lit."""
    n = len(pos)
    has_expected, has_battery = flags[0] == 1, flags[1] == 1
    # flags[47] above 0 (--look-reach): the thousandths of a metre within which the brain takes the camera to read the
    # tags; its look, the walls it faces and its glances go no farther (experiment 194). Else forage2d.TAG_REACH.
    assumed = flags[47] / 1000.0 if flags[47] > 0 else np.inf
    blocks = (np.arange(BLOCKS) + 0.5) * BLOCK * CELL - EXTENT
    for r in prange(n):
        px, py, hd = pos[r, 0], pos[r, 1], heading[r]
        cos_h, sin_h = math.cos(hd), math.sin(hd)
        # The camera looks off the body's heading by its pan (forage2d.PAN_LIMIT; FastReflex's pan).
        cam = hd + pan[r] if pan[r] != 0.0 else hd
        cos_c, sin_c = math.cos(cam), math.sin(cam)
        touched = np.empty(TOUCHED + CONE_CELLS * flags[5] + walls.shape[1] * (CAMERA_STEPS + 1), np.int64)
        old = np.empty(len(touched))
        t_count = 0
        # The surprise: the gains learn the body, and a move much shorter than expected marks what was in the way.
        if has_expected:
            dx, dy = px - last_pos[r, 0], py - last_pos[r, 1]
            c, s = math.cos(last_heading[r]), math.sin(last_heading[r])
            actual = (c * dx + s * dy, -s * dx + c * dy, wrap(hd - last_heading[r]))
            e = expected[r]
            length = math.sqrt(e[0] * e[0] + e[1] * e[1])
            progress = (actual[0] * e[0] + actual[1] * e[1]) / max(length, 1e-6) ** 2
            blocked = length > NOTICE and progress < BLOCKED
            if not blocked and alive[r]:
                for a in range(3):
                    gain_sums[r, 0, a] += actual[a] * e[a]
                    gain_sums[r, 1, a] += e[a] * e[a]
            if blocked:
                angle = last_heading[r] + math.atan2(e[1], e[0])
                for spread in (-0.4, 0.0, 0.4):
                    k, inside = cell(px + (RADIUS + 0.05) * math.cos(angle + spread),
                                     py + (RADIUS + 0.05) * math.sin(angle + spread))
                    if inside:
                        old[t_count] = grid[r, k]
                        grid[r, k] += OCCUPIED
                        touched[t_count] = k
                        t_count += 1
        # With flags[44] above 0 (--walk-gain) a robot prices its walks at its own pace: WALK and PACE, and the
        # prices a metre of flags[22] and flags[39], times the square of flags[44] thousandths over its forward gain
        # as its gains have learnt it. What the gains learn is about the square root of the body's own gain (the
        # move expected already holds the gain learnt), so the square is how much slower it walks than the robots
        # of flags[44]'s gain, those whose walks set WALK and PACE (experiment 142's films, nominal). Experiment 186:
        # in the robust world the slowest robots, half as fast, died in 27 of their 30 arena-worlds in the ten flats.
        price = 1.0
        if flags[44] > 0:
            price = (flags[44] / 1000 / max(gain_sums[r, 0, 0] / gain_sums[r, 1, 0], 0.1)) ** 2
        walk, pace = WALK * price, PACE * price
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
        # The senses. With its battery below flags[11] thousandths (an explorer's, --teach-explore) and no plate it
        # holds lit, they show the plates it holds dark: hungry, it goes to the nearest plate it knows and waits there.
        # So too below flags[13] thousandths once its memory knows flags[14] plates (--dark-fed: the teacher exploring
        # fed goes back to a plate as it gets hungry, rather than lying down where it is; experiment 121). With
        # flags[22] (--dark-relight), of the plates it holds dark they show the one cheapest to eat from, in seconds of
        # lying: flags[22] thousandths a metre walked, as the crow flies, and the wait left on arrival (PACE seconds a
        # metre), rather than the nearest, often the one that has just run out under it and relights last
        # (experiment 145). With flags[23] too (--dark-afford), the nearest of those its battery lasts that cost lying
        # (flags[23] seconds of lying a whole battery), as the wait drains the battery wherever it lies and only the
        # walk costs the score: the cheapest only if its battery lasts none. With flags[24] at least 0 (--dark-reserve)
        # the battery below which they show them once its memory knows flags[14] plates (and above which the teacher
        # explores fed, its state[6]; see teach) is not flags[13]'s but what the walk to the nearest plate it holds
        # dark and the wait there for the relight its memory expects take, WALK seconds of lying a metre walked as the
        # crow flies and PACE seconds a metre (flags[26] seconds of lying a whole battery), plus flags[24] thousandths
        # of a battery: it explores on what it can spare and goes back in time to lie there till the plate relights
        # (experiment 148). With flags[25] at least 0 (--lit-afford), lying on a plate it knows, a plate it holds lit
        # whose walk its battery does not last with flags[25] thousandths of a battery to spare is not shown: it
        # waits on its own rather than die on the way (experiments 143 and 148); the walk costs WALK seconds of lying a
        # metre as the crow flies, or with flags[39] above 0 (--lit-afford-price) flags[39] thousandths of a second:
        # the last walks it died on cost a median 91 a metre it gained (experiment 172). With flags[27] (--dark-idle)
        # and the frontier sensed, once none is left they show them at any battery: fed with nothing left to find, it
        # goes back to a plate to wait there for the relight, rather than lie down where it is (experiment 149). With
        # flags[30] at least 0 (--dark-lasts), while a frontier is left, a plate it holds dark whose walk and wait (as
        # --dark-reserve prices them) its battery does not last with flags[30] thousandths of a battery to spare is
        # not shown: hiding every one, the teacher explores (its state[15]; see teach) rather than lie down on a plate
        # it would die waiting at (experiment 150's deaths). With flags[33] at least 0 (--dark-early), when no plate
        # held lit is shown and its battery lasts the walk to and the wait at none it holds dark (as --dark-reserve
        # prices them), they show the nearest it has held dark for flags[33] s or more, hungry or not: the memory
        # holds a plate dark for the world's longest dark time, so a robot that cannot last that checks the plate as
        # soon as it may have relit, rather than learn of the relight too late to walk there (experiments 152 and
        # 159), while a fed one still waits for the plate to fill. With flags[34] at least 0 (--lit-explore), while
        # a frontier is left that its battery reaches (WALK seconds of lying a metre, as the crow flies) with flags[34]
        # thousandths of a battery to spare, they show no plate held lit: fed, the teacher explores on what it can
        # spare rather than eat or lie on a plate it knows (getting up as a charge stops), and goes back to eat as its
        # battery runs down; dying, it knew a median 3 of its 6 to 7 plates, the floor of most of the others never
        # looked at (experiment 167). So the food's senses are taken after the frontier's, which neither read nor
        # change them.
        count = 0
        for k in range(TAG_LIMIT):
            if known[r, k]:
                count += 1
        on_plate = with_sleep and asleep[r] > 0 and best < 0.25
        own = nearest
        # With flags[31] at least 0 (--explore-patience): the metres walked for the frontier (its way's aim at the
        # last decision) since the memory last learnt a plate.
        if flags[31] >= 0:
            if aim[r, 2] == AIM_FRONTIER:
                explored[r, 0] += math.sqrt((px - last_pos[r, 0]) ** 2 + (py - last_pos[r, 1]) ** 2)
            if count > explored[r, 1]:
                explored[r, 0] = 0.0
            explored[r, 1] = count
        if flags[45] >= 1 and has_expected:
            explored[r, 2] += math.sqrt((px - last_pos[r, 0]) ** 2 + (py - last_pos[r, 1]) ** 2)
        if flags[24] >= 0:
            line, near_dark = np.inf, np.inf
            for k in range(TAG_LIMIT):
                if known[r, k] and until[r, k] > now:
                    d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2)
                    if d < near_dark:
                        near_dark = d
                        line = (walk * d + max(until[r, k] - now - pace * d, 0.0)) / flags[26] + flags[24] / 1000
            if tutor.shape[1] > 0:
                tutor[r, 6] = line
            hungry = battery[r] * 1000 < flags[11] or (battery[r] < line and count >= flags[14])
        else:
            hungry = battery[r] * 1000 < flags[11] or (battery[r] * 1000 < flags[13] and count >= flags[14])
        # With flags[50] at least 0 (--dark-reserve-any), holding no plate lit, below the battery the walk to the
        # nearest plate held dark and the wait there take (as --dark-reserve's line) plus flags[50] thousandths of a
        # battery, it is hungry at any count of plates known: exploring as a plate empties, it goes back in time to
        # wait for one to relight, rather than explore its battery away below any wait (experiment 202's films: 11
        # of 17 deaths asleep got up to explore as their plate emptied, which would have relit in time).
        if flags[50] >= 0 and not hungry:
            line, near_dark, lit = np.inf, np.inf, False
            for k in range(TAG_LIMIT):
                if known[r, k] and until[r, k] <= now:
                    lit = True
                elif known[r, k]:
                    d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2)
                    if d < near_dark:
                        near_dark = d
                        line = (walk * d + max(until[r, k] - now - pace * d, 0.0)) / flags[26] + flags[50] / 1000
            hungry = not lit and battery[r] < line
        hidden = w_out.shape[2] - 1
        inputs = w_in.shape[2] - hidden
        x = np.zeros(inputs + hidden)
        x[0], x[1], x[2] = 1.0, reading[r] / SONAR_MAX, battery[r]
        x[3], x[4], x[5] = heat_level(temperature[r]), overheated[r], seen[r]
        x[6], x[7] = seen[r] * bearing[r] / FIELD, seen[r] * distance[r] / REACH
        for q in range(4):
            danger = 0.0
            for spread in (0.0, -0.4, 0.4):
                a = hd + spread + q * 0.5 * math.pi
                k, inside = cell(px + (RADIUS + 0.1) * math.cos(a), py + (RADIUS + 0.1) * math.sin(a))
                danger = max(danger, max(grid[r, k], 0.0) / LIMIT if inside else 1.0)
            x[13 + q] = danger
        near, far, gx, gy = 0, np.inf, 0.0, 0.0
        glancing, turn_to = False, 0.0
        view = np.full(2, -1, np.int64)
        if frontier:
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
            # With flags[12] (--frontier-turn) a block's distance counts flags[12] thousandths of a metre more a
            # radian it lies off the heading: else the nearest flips behind the robot as it turns to look at the one
            # before, and it spins on the spot. With flags[16] (--frontier-reach) the frontier is the unlooked cell
            # cheapest to walk to (reach), not the nearest block as the crow flies, which may lie behind a wall or
            # outside the flat; the target (gx, gy) is then that cell, else the block's centre. flags[16] 2
            # (--frontier-free): walked to over the floor the map holds free; 3 (--frontier-fallback): so, else over
            # the cells it does not hold free too, as a doorway the look marked looked at but the map not free walls
            # the free floor in (experiment 166). With flags[35] (--frontier-border) a block's cells not looked at
            # beside a block that is open are frontier too (reach; issue 58). With flags[28] (--frontier-face) the
            # camera faces the map's walls (face_walls) and a viewpoint of a side not faced is frontier too (reach),
            # flags[29] thousandths of a metre dearer (-1: only once no floor frontier is left; --face-price):
            # within VIEW_AT of it the target is that side's cell, to face it; and facing it (within half the field)
            # with that side still not faced, as when the map holds another obstacle before it, it gives that side up.
            # With flags[41] at least 1 (--face-until) the viewpoints are frontier only while the memory knows fewer
            # than flags[41] plates (experiments 151 to 157: knowing every plate, it walked on to them for hours).
            if flags[16] >= 1:
                border = flags[35] == 1
                price = flags[29] / 1000.0 if flags[29] >= 0 else np.inf
                viewpoints = flags[28] == 1 and (flags[41] < 0 or count < flags[41])
                if flags[28] == 1 or flags[45] >= 1:
                    face_walls(grid[r], faced[r], ex, ey, cam, assumed)
                # With flags[36] at least 0 (--frontier-renew): once no frontier can be reached while its memory
                # knows fewer plates than its flat has (renew[r, 0]) and its battery is at least flags[37]
                # thousandths, it forgets the floor it has looked at, at most once every flags[36] s, and looks at it
                # all again: a plate whose tag it never read, its floor held looked at, and the rooms past a doorway
                # whose blocks closed (issue 58) have no frontier left leading to them (experiment 170). With
                # flags[38] (--frontier-reopen) it forgets only the blocks' counts: the cells not looked at in the
                # blocks looked at enough, as along the walls where the camera's rays stopped, are frontier again
                # (experiment 171: where it died so, an unknown plate's tag was never in sight since it woke).
                found = -1
                for again in range(2):
                    if viewpoints:
                        found = reach(grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0, flags[9],
                                      float(flags[10]), flags[16] >= 2, faced[r], view, price, border)
                        if found < 0 and flags[16] == 3:
                            found = reach(grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0, flags[9],
                                          float(flags[10]), False, faced[r], view, price, border)
                    else:
                        found = reach_kept(kept[r], grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0,
                                           flags[9], float(flags[10]), flags[16] >= 2, border)
                        if found < 0 and flags[16] == 3:
                            found = reach_kept(kept[r], grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0,
                                               flags[9], float(flags[10]), False, border)
                    if found < 0:
                        renew[r, 2] = 0.0
                    if found >= 0 or again == 1 or flags[36] < 0 or count >= renew[r, 0] \
                            or now - renew[r, 1] < flags[36] or battery[r] * 1000 < flags[37]:
                        break
                    if flags[38] == 0:
                        looked[r, :] = 0.0
                    counts[r, :] = 0.0
                    kept[r, :, 0] = 0.0
                    renew[r, 1], renew[r, 2] = now, 1.0
                # With flags[42] at least 0 (--face-way) a viewpoint is frontier only while the battery spares the walk
                # to it and on to the plate the memory knows nearest it, lit or dark, as the crow flies, with flags[42]
                # thousandths of a battery to spare; else the floor frontier is sought alone. Knowing no plate, the
                # robot has none to go back to, and the viewpoints stay (experiment 178: woken on a dark plate, it
                # walked from viewpoint to viewpoint until its battery ran out).
                if found >= 0 and view[0] >= 0 and flags[42] >= 0:
                    vx, vy = (found // GRID + 0.5) * CELL - EXTENT, (found % GRID + 0.5) * CELL - EXTENT
                    back = np.inf
                    for k in range(TAG_LIMIT):
                        if known[r, k]:
                            back = min(back, math.sqrt((vx - food[r, k, 0]) ** 2 + (vy - food[r, k, 1]) ** 2))
                    if back < np.inf and battery[r] * flags[26] < \
                            walk * (math.sqrt((vx - px) ** 2 + (vy - py) ** 2) + back) + flags[42] / 1000 * flags[26]:
                        view[0], view[1] = -1, -1
                        found = reach_kept(kept[r], grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0,
                                           flags[9], float(flags[10]), flags[16] >= 2, border)
                        if found < 0 and flags[16] == 3:
                            found = reach_kept(kept[r], grid[r], looked[r], counts[r], px, py, hd, flags[12] / 1000.0,
                                               flags[9], float(flags[10]), False, border)
                if found >= 0:
                    gx, gy = (found // GRID + 0.5) * CELL - EXTENT, (found % GRID + 0.5) * CELL - EXTENT
                    near = (found // GRID) // BLOCK * BLOCKS + (found % GRID) // BLOCK
                    if view[0] >= 0 and (gx - px) ** 2 + (gy - py) ** 2 < VIEW_AT ** 2:
                        gx, gy = (view[0] // GRID + 0.5) * CELL - EXTENT, (view[0] % GRID + 0.5) * CELL - EXTENT
                        if abs(wrap(math.atan2(gy - ey, gx - ex) - hd)) < FIELD / 2:
                            faced[r, view[0]] |= 1 << view[1]
                    far = math.sqrt((gx - px) ** 2 + (gy - py) ** 2)
            else:
                best_cost = np.inf
                for b in range(BLOCKS * BLOCKS):
                    if counts[r, b] < UNLOOKED * BLOCK * BLOCK:
                        d = math.sqrt((blocks[b // BLOCKS] - px) ** 2 + (blocks[b % BLOCKS] - py) ** 2)
                        c = d
                        if flags[12] > 0:
                            off = abs(wrap(math.atan2(blocks[b % BLOCKS] - py, blocks[b // BLOCKS] - px) - hd))
                            c = d + flags[12] / 1000.0 * off
                        if c < best_cost:
                            near, far, best_cost = b, d, c
                gx, gy = blocks[near // BLOCKS], blocks[near % BLOCKS]
            # Its patience (flags[31], --explore-patience): once its memory knows flags[32] plates and it has walked
            # more than flags[31] thousandths of a metre for the frontier since it last learnt one, the frontier's
            # senses go quiet, as when none is left, until it learns another (experiment 153: fed, it explored on
            # long after it knew every plate).
            if flags[31] >= 0 and count >= flags[32] and explored[r, 0] * 1000 > flags[31]:
                far = np.inf
            # The frontier left since it forgot the floor (flags[36]) is the errand of a fed robot: it goes quiet
            # while the battery is below flags[37] thousandths, and once the memory knows every plate of the flat.
            if renew[r, 2] == 1.0 and (battery[r] * 1000 < flags[37] or count >= renew[r, 0]):
                far = np.inf
            # With flags[40] at least 0 (--frontier-renew-way) it goes quiet too unless the battery spares the walk to
            # it and on to the plate held lit nearest it, as the crow flies, with flags[40] thousandths of a battery
            # to spare: with none held lit it is quiet, and the robot waits by its plate (experiment 171: followed
            # with none held lit, the renewed frontier left it astray, or without the battery to wait).
            if renew[r, 2] == 1.0 and flags[40] >= 0 and far < np.inf:
                back = np.inf
                for k in range(TAG_LIMIT):
                    if known[r, k] and until[r, k] <= now:
                        back = min(back, math.sqrt((gx - food[r, k, 0]) ** 2 + (gy - food[r, k, 1]) ** 2))
                if battery[r] * flags[26] < walk * (far + back) + flags[40] / 1000 * flags[26]:
                    far = np.inf
            # With flags[45] at least 1 (--glance), while its memory knows fewer than flags[45] plates, awake, and
            # once it has walked flags[46] thousandths of a metre or more since its last sweep of glances ended, it
            # turns on the spot to the side of a wall not faced the least turn faces (glance), floor frontier or none:
            # the way's target is GLANCE_AT along that direction, and the digest teacher turns only (see below). With
            # none left, the sweep ends. Lying, it does not get up to glance: it waits for its plate.
            if flags[45] >= 1 and count < flags[45] and not (with_sleep and asleep[r] > 0) \
                    and explored[r, 2] * 1000 >= flags[46]:
                turn_to = glance(grid[r], faced[r], px, py, hd, assumed)
                if turn_to < np.inf:
                    glancing = True
                    view[0], view[1] = -1, -1
                    gx, gy = px + GLANCE_AT * math.cos(hd + turn_to), py + GLANCE_AT * math.sin(hd + turn_to)
                    far = GLANCE_AT
                else:
                    explored[r, 2] = 0.0
            if far < np.inf:
                way = wrap(math.atan2(gy - py, gx - px) - hd)
                x[17], x[18], x[19], x[20] = 1.0, min(far, 4.0) / 4, math.sin(way), math.cos(way)
        if flags[27] == 1 and frontier and far == np.inf:
            hungry = True
        nearest, best, least = 0, np.inf, np.inf
        too_long = False
        early = False
        lit_hidden = flags[34] >= 0 and far < np.inf and \
            battery[r] * flags[26] >= walk * far + flags[34] / 1000 * flags[26]
        # With flags[48] at least 0 (--dark-last), lying on a plate it holds dark whose relight the memory expects
        # after its battery runs out lying (flags[26] seconds of lying a whole battery), once its battery lasts the
        # walk (WALK seconds of lying a metre, as the crow flies) to the plate held dark whose relight the memory
        # expects soonest, sooner than its own, with less than flags[48] thousandths of a battery to spare, the senses
        # show that plate, as no plate held lit is shown: the teacher gets up for a last walk rather than die waiting,
        # and the plates have had the most time to relight (experiment 198: in 19 of 25 such deaths the robot lay on
        # the plate it emptied last, and the one it would walk to was lit on arrival in 23). Up, the senses show it
        # (the plate nearest the last decision's aim) till it lies down again or a plate held lit is shown. With
        # flags[49] at least 0 (--dark-last-relight), the last walk takes each plate held dark (its own, whether to set
        # out at all, and those it may walk to) to relight flags[49] s after the memory found it dark, the world's
        # shortest dark time, rather than at the memory's wait, its longest (experiment 202's rule).
        last_to = -1
        if flags[48] >= 0:
            if aim[r, 2] == AIM_LAST and not (with_sleep and asleep[r] > 0):
                gap = np.inf
                for k in range(TAG_LIMIT):
                    if known[r, k]:
                        d = math.sqrt((aim[r, 0] - food[r, k, 0]) ** 2 + (aim[r, 1] - food[r, k, 1]) ** 2)
                        if d < gap:
                            last_to, gap = k, d
            elif on_plate and until[r, own] > now and battery[r] * flags[26] < relight_at(
                    until[r, own], misses[r, own], regrow[r], growth[r], flags[49]) - now:
                soonest = relight_at(until[r, own], misses[r, own], regrow[r], growth[r], flags[49])
                for k in range(TAG_LIMIT):
                    if known[r, k] and now < until[r, k]:
                        relit = relight_at(until[r, k], misses[r, k], regrow[r], growth[r], flags[49])
                        if relit < soonest:
                            last_to, soonest = k, relit
                if last_to >= 0:
                    spare = battery[r] * flags[26] - walk * math.sqrt(
                        (px - food[r, last_to, 0]) ** 2 + (py - food[r, last_to, 1]) ** 2)
                    if not 0.0 <= spare < flags[48] / 1000 * flags[26]:
                        last_to = -1
        last_walk = False
        # The plates held lit; then (--dark-last) the last walk's; then (--dark-early), its battery lasting the walk
        # to and the wait at none held dark, those held dark that may have relit; then, hungry, every plate held dark.
        for kind in range(3):
            if best < np.inf or (kind == 2 and not hungry):
                break
            if kind == 1 and last_to >= 0:
                nearest, best = last_to, math.sqrt((px - food[r, last_to, 0]) ** 2 + (py - food[r, last_to, 1]) ** 2)
                last_walk = True
                break
            if kind == 1:
                lasts_one = flags[33] < 0
                for k in range(TAG_LIMIT):
                    if known[r, k] and until[r, k] > now:
                        d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2)
                        if battery[r] * flags[26] >= walk * d + max(until[r, k] - now - pace * d, 0.0):
                            lasts_one = True
                if lasts_one:
                    continue
            if kind == 0 and lit_hidden:
                continue
            for k in range(TAG_LIMIT):
                if not known[r, k] or (kind == 0 and until[r, k] > now):
                    continue
                if kind == 1 and (until[r, k] <= now or now < until[r, k] - regrow[r] * math.exp(
                        min(growth[r] * misses[r, k], GROWTH_LIMIT)) + flags[33]):
                    continue
                d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2)
                if flags[25] >= 0 and on_plate and (until[r, k] <= now or kind == 1) and d >= 0.25 \
                        and battery[r] * flags[26] < (flags[39] / 1000 * price if flags[39] > 0 else walk) * d + \
                        flags[25] / 1000 * flags[26]:
                    continue
                if flags[30] >= 0 and kind == 2 and far < np.inf and until[r, k] > now and battery[r] * flags[26] < \
                        walk * d + max(until[r, k] - now - pace * d, 0.0) + flags[30] / 1000 * flags[26]:
                    too_long = True
                    continue
                cost = d
                if kind == 2 and flags[22] > 0:
                    cost = flags[22] / 1000 * price * d + max(until[r, k] - now - pace * d, 0.0)
                    if flags[23] > 0 and cost <= battery[r] * flags[23]:
                        cost = d - 1e9
                if cost < least:
                    nearest, best, least = k, d, cost
                    early = kind == 1
        any_food = 1.0 if best < np.inf else 0.0
        towards = wrap(math.atan2(food[r, nearest, 1] - py, food[r, nearest, 0] - px) - hd)
        face = wrap(food[r, nearest, 2] - hd)
        x[8] = any_food
        x[9] = any_food * min(best, 4.0) / 4 if any_food > 0 else 0.0
        x[10], x[11], x[12] = any_food * math.sin(towards), any_food * math.cos(towards), any_food * face / math.pi
        goal[r, 0], goal[r, 1] = (gx, gy) if far < np.inf else (np.nan, np.nan)
        if any_food > 0:
            aim[r, 0], aim[r, 1] = food[r, nearest, 0], food[r, nearest, 1]
            aim[r, 2] = AIM_LAST if last_walk else AIM_PLATE if until[r, nearest] <= now else \
                AIM_EARLY if early else AIM_DARK
        elif far < np.inf:
            aim[r, 0], aim[r, 1], aim[r, 2] = gx, gy, AIM_GLANCE if glancing else AIM_FRONTIER
        else:
            aim[r, 0], aim[r, 1], aim[r, 2] = np.nan, np.nan, AIM_NONE
        stopped = 1.0 - overheated[r]
        teacher = rule_set.shape[1] > 0
        if teacher:
            out = np.zeros(3)
            fx = gx if far < np.inf else 0.0
            fy = gy if far < np.inf else 0.0
            if hand(grid[r], px, py, hd, x, food[r, nearest, 0], food[r, nearest, 1], food[r, nearest, 2], best,
                    any_food, fx, fy, far < np.inf, rule_set[r], out, float(flags[6]), flags[9], float(flags[10])):
                if view[0] >= 0:
                    faced[r, view[0]] |= 1 << view[1]
                else:
                    counts[r, (near // BLOCKS) * BLOCKS + near % BLOCKS] = BLOCK * BLOCK
                    kept[r, :, 0] = 0.0
            for a in range(3):
                command[r, a] = out[a] * stopped
                taught[r, a] = command[r, a]
        if with_path and (pupil or not teacher):
            tx, ty, has = food[r, nearest, 0], food[r, nearest, 1], any_food > 0
            if not has and frontier and far < np.inf:
                tx, ty, has = gx, gy, True
            if glancing and any_food == 0:
                x[17 + 4 * frontier], x[18 + 4 * frontier] = math.sin(turn_to), math.cos(turn_to)
                x[19 + 4 * frontier] = GLANCE_AT / 4
            else:
                path_inputs(grid[r], px, py, hd, tx, ty, has, x, 17 + 4 * frontier, float(flags[6]), flags[9],
                            float(flags[10]))
        if with_near and any_food > 0:
            at = 17 + 4 * frontier + 3 * with_path
            # The plate's frame: out from the tag's wall (the way the robot docked faces back), and along the wall.
            ox, oy = -math.cos(food[r, nearest, 2]), -math.sin(food[r, nearest, 2])
            dx, dy = px - food[r, nearest, 0], py - food[r, nearest, 1]
            x[at] = min(max(best * math.cos(towards) / NEAR_SCALE, -1.0), 1.0)
            x[at + 1] = min(max(best * math.sin(towards) / NEAR_SCALE, -1.0), 1.0)
            x[at + 2] = min(max(dx * ox + dy * oy + approach, 0.0), 1.0)
            x[at + 3] = min(max((dy * ox - dx * oy) / NEAR_SCALE, -1.0), 1.0)
            x[at + 4] = 1.0 if best < 1.0 else 0.0
        if with_sleep:
            at = 17 + 4 * frontier + 3 * with_path + 5 * with_near
            x[at], x[at + 1] = asleep[r], charging[r]
            # Charged since it lay down, as the teacher's state[9] (teach): sensed with flags[17]
            # (planner2d.CHARGED_INPUTS, the last input); with flags[17] 2, then whether it was charging at the last
            # decision, as the teacher's state[10] (the last input; experiment 209).
            since[r] = 0.0 if asleep[r] <= 0 else 1.0 if charging[r] > 0 else since[r]
        # The plates its memory knows, lit or dark (planner2d.KNOWN_INPUTS): the network has the input if it has more
        # than the senses above.
        plates = 0.0
        for k in range(TAG_LIMIT):
            if known[r, k]:
                plates += 1.0
        with_plates = inputs > 17 + 4 * frontier + 3 * with_path + 5 * with_near + 2 * with_sleep + flags[17]
        if with_plates:
            plates = min(plates, KNOWN_SCALE)
            x[inputs - 1 - flags[17]] = plates / KNOWN_SCALE
        if flags[17] >= 1:
            x[inputs - flags[17]] = since[r]
        if flags[17] == 2:
            x[inputs - 1] = was
        if tutor.shape[1] > 0:
            tutor[r, 4] = plates
            tutor[r, 15] = 1.0 if too_long and best == np.inf else 0.0
            teach(x, 17 + 4 * frontier, 17 + 4 * frontier + 3 * with_path + 5 * with_near, tutor[r], taught[r])
            # Glancing, it turns on the spot: the way's target is no place to walk to.
            if glancing and any_food == 0:
                taught[r, 1], taught[r, 2] = 0.0, 0.0
        if pupil or not teacher:
            for i in range(inputs):
                sensed[r, i] = x[i]
            for q in range(hidden):
                x[inputs + q] = h[r, q]
            for q in range(hidden):
                s = 0.0
                for i in range(len(x)):
                    s += w_in[r, q, i] * x[i]
                h[r, q] = math.tanh(s)
            if not (teacher and lead[r]):
                for a in range(3):
                    s = w_out[r, a, 0]
                    for q in range(hidden):
                        s += w_out[r, a, q + 1] * h[r, q]
                    command[r, a] = math.tanh(s + noise[r, a]) * stopped
                if with_sleep:
                    s = w_out[r, 3, 0]
                    for q in range(hidden):
                        s += w_out[r, 3, q + 1] * h[r, q]
                    command[r, 3] = math.tanh(s + noise[r, 3])
            if pupil and not teacher and lead[r]:
                for a in range(3):
                    command[r, a] = taught[r, a] * stopped
                if with_sleep:
                    command[r, 3] = taught[r, 3]
        if asleep[r] > 0 or (with_sleep and command[r, 3] > 0):
            for a in range(3):
                command[r, a] = 0.0
        # What it expects the command to do, for the next surprise.
        features = np.empty(8)
        for a in range(3):
            features[a], features[3 + a] = command[r, a], previous[r, a]
        features[6], features[7] = heat_level(temperature[r]), overheated[r]
        move = model_move(features, w1, b1, w2, b2, w3, b3, x_mean, x_std, y_mean, y_std)
        for a in range(3):
            expected[r, a] = move[a] * gain_sums[r, 0, a] / gain_sums[r, 1, a]
            previous[r, a] = command[r, a]
        last_pos[r, 0], last_pos[r, 1], last_heading[r] = px, py, hd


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


class FastReflex:
    """planner2d.Reflex's interface (an agent for forage2d.run) on the compiled step."""

    def __init__(self, model, params, copies, life, hand=False, rules=None, hidden=None, occlude=False, tutor=False,
                 cone=False, walls=False, wall=0, dark_after=1, emptied=False, clean=False, margin=INFLATE, unknown=1,
                 explore=None, turn=0.0, until=None, fed=None, fed_until=None, wait=None, dark_fed=None,
                 keep_relight=False, reach=False, charged=False, hold=0, free=False, depth=0.0, known=False,
                 through=0.0, camera_margin=0.0, stay=None, relight=0.0, afford=False, reserve=None,
                 lit_afford=None, dark_idle=False, face=False, face_price=0.0, dark_hold=None, lasts=None,
                 patience=None, early=None, fallback=False, lit_explore=None, border=False, renew=None,
                 reopen=False, lit_price=None, renew_way=None, face_until=None, face_way=None, look_near=False,
                 wait_far=None, walk_gain=None, glance=None, glance_every=0.0, pan=None, look_reach=None, last=None,
                 last_relight=None, reserve_any=None, know_relight=False, lie_within=None, dark_lying=False,
                 map_forget=None):
        """With hand, params are the baseline's RULES numbers (n x RULES) rather than a network's weights. With rules
        (n x RULES), a pupil: the network learns from the rules (see step); lead says who obeys the rules, and every
        call leaves the rules' commands in taught and the network's inputs in sensed (rules n x 0: another teacher
        whose commands the caller puts in taught before every call). hidden: the network's units, if
        known (else read from the params' number, see planner2d.layout). occlude: the camera's look stops at what
        the map holds as an obstacle (see planner2d.Reflex.nearest_frontier). tutor: a pupil of the digest teacher
        (teach, issue 42), which reads the network's own inputs: it needs the frontier, the way, the plate near and
        the sleep; lead all, as made, it is the teacher itself. cone: the map takes the sonar's echoes by its cone
        (see cone), not only along its centre line (issue 48). walls: the map starts with the true walls
        (know_walls). wall: the way's wall cost, in free steps (see path; 0: none). dark_after: the decisions in a
        row on a plate, facing its tag, without seeing it, after which the memory holds the plate dark (see step).
        emptied: the memory also holds a plate dark once its charge stops while the robot still asks to sleep on it
        (see step). clean: the map never holds a cell off every true surface as more than unknown (on_surfaces; a
        diagnostic of what its false walls cost, issue 48). margin: how many cells round an obstacle the way holds as
        near it (see path's r; INFLATE). unknown: what a step of the way into a cell the map holds no evidence of
        costs, in free steps (see path; 1: as a free one; issue 49). explore: with tutor, the battery above which the
        teacher explores rather than waits (see teach; None: never), and below which the senses show the plates the
        memory holds dark too (see step); without tutor, only the senses (a pupil of the explorer teacher sensing as it
        learnt; planner2d's --dark-below). turn: the metres a radian off the heading adds to a frontier block's
        distance when choosing the nearest (see step; 0: none). until: with tutor, how many plates the teacher must
        know (lit or dark) to stop exploring (see teach; None: it never stops). fed, fed_until: with tutor, a second
        explore battery and number of plates (see teach; None: never, never stops). wait: with tutor, the battery above
        which the teacher waits on a plate that has charged it for that plate to relight (see teach; None: never).
        dark_fed: (battery, plates): below that battery, once the memory knows that many plates, the senses show the
        plates it holds dark too (see step; None: never; planner2d's --dark-fed). keep_relight: a plate found dark
        while the memory already holds it dark keeps the relight the memory expects, rather than starting the wait
        again; a charge that stops still starts it (see step; planner2d's --keep-relight). reach: the frontier is the
        unlooked cell cheapest to walk to over the map, not the nearest block as the crow flies (see reach; planner2d's
        --frontier-reach; issue 55). charged: the network also senses whether its plate has charged it since it lay
        down, its last input (planner2d.CHARGED_INPUTS: its params' number does not say so; planner2d's
        --sense-charged); 2: then also whether it was charging at the last decision, the last input. hold: with
        tutor, for how many decisions after a charge stops the teacher holds its call to get up made then (see
        teach; --teach-hold-rise; 0: none). free: with reach, the way to the frontier goes on only from
        cells the map holds free (see reach; planner2d's --frontier-free; experiment 137). depth: with
        occlude, how far (m) the look goes on past the first cell the map holds as an obstacle (see look; planner2d's
        --occlude-depth; experiment 139; 0: it stops there). known: with depth, past that cell the look goes on only
        over cells the map knows, to the first it knows nothing of (see look; planner2d's --occlude-known). through:
        with known, how far (m, at most depth) past that cell the look first goes on over any cells, a wall's
        thickness (see look; planner2d's --occlude-wall; experiment 142; 0: none). camera_margin: the camera's
        reading over 1 + this is as far as the map takes the floor free along its ray (see camera_ray; planner2d's
        --camera-margin; issue 57; 0: up to a cell short of the reading), and a ray that reads no wall looks only that
        far (see look). look_near: with the world's camera near limit (forage2d.wall_bound), a ray at that limit looks
        no farther (see step; planner2d's --look-near; experiment 181). look_reach: the metres (above 0, at most
        forage2d.TAG_REACH) within which the brain takes the camera to read the tags: its look, the walls it faces and
        its glances go no farther, as a tag farther off goes unread when the camera reads less far (SPIDER_TAG_REACH;
        see step; planner2d's --look-reach; experiment 194; None: TAG_REACH). stay: with tutor, the battery below which
        the teacher, lying on a plate, gets up for no plate held lit FAR or farther (see teach; --teach-stay; experiment
        143; None: never). relight: with the plates held dark sensed (explore or dark_fed), the seconds of lying a
        metre walked to one is worth: the senses show the one cheapest to eat from, the walk and the wait left on
        arrival, not the nearest (see step; planner2d's --dark-relight; experiment 145; 0: the nearest). afford: with
        relight, of those plates the senses show the nearest whose cost its battery lasts lying, the cheapest only if
        it lasts none (see step; planner2d's
        --dark-afford; experiment 145). reserve: with dark_fed, the battery to spare (at least 0) over what the walk to
        the nearest plate held dark and the wait there for its relight take, below which the senses show the plates
        held dark (rather than below dark_fed's battery) and above which the teacher explores fed (rather than above
        fed; see step; planner2d's --dark-reserve; experiment 148; None: dark_fed's and fed). reserve_any: the battery
        to spare (at least 0) over what the walk to the nearest plate held dark and the wait there for its relight
        take, below which, while it holds no plate lit, the senses show the plates held dark too, at any count of
        plates known: the teacher stops exploring in time to go back and wait there (see step; planner2d's
        --dark-reserve-any; experiment 203; None: never). lit_afford: the battery
        to spare (at least 0) over a walk to a plate held lit, lying on a plate it knows, without which the senses do
        not show that plate (see step; planner2d's --lit-afford; experiment 148; None: they always do). lit_price: with
        lit_afford, the seconds of lying (above 0) a metre of that walk costs as the crow flies (planner2d's
        --lit-afford-price; experiment 172; None: WALK). walk_gain: the forward gain its gains learn in the world
        whose walks set WALK and PACE (above 0): each robot prices its walks at its own pace, WALK, PACE and the
        prices a metre of relight and lit_price times the square of walk_gain over its forward gain learnt (see step;
        planner2d's --walk-gain; experiment 186; None: at WALK and PACE). dark_idle:
        with the frontier sensed, once none is left the senses show the plates held dark at any battery (see step;
        planner2d's --dark-idle; experiment 149). face: with reach, the camera faces the map's walls, and a viewpoint
        of a wall's side not faced is frontier too (see FACE_RAYS; planner2d's --frontier-face; issue 53), face_price
        metres dearer than its way (inf: only once no floor frontier is left; planner2d's --face-price), and with
        face_until only while the memory knows fewer than face_until plates (planner2d's --face-until; experiment 178;
        None: at any count), and with face_way only while the battery spares, by face_way (0 to 1), the walk to the
        viewpoint and on to the plate the memory knows nearest it, lit or dark, as the crow flies: else the floor
        frontier alone is sought (see step; planner2d's --face-way; experiment 180; None: any battery). glance: with
        reach, while the memory knows fewer than glance plates (at least 1), awake, it turns on the spot to the side
        of a wall the camera has not faced that the least turn faces, and the digest teacher turns only (see glance
        and step; planner2d's --glance; experiment 190; None: never), once it has walked glance_every metres or more
        since its last sweep of glances ended (planner2d's --glance-every; 0: whenever one is left). pan: the
        degrees (at most forage2d.PAN_LIMIT) the camera turns off the body's heading, to the left and to the right
        in turn, looking ahead between (panned; planner2d's --pan; experiment 193; None: it looks ahead): the
        commands get a fifth column, the camera's turn for its next look. dark_hold: the
        seconds (above 0) the memory holds a plate dark at its first miss, each miss more still the brain's growth
        times longer (see step; planner2d's --dark-hold; experiment 152; None: the brain's own). lasts: with the plates
        held dark sensed (explore or dark_fed) and the frontier, the battery to spare (at least 0) over the walk to a
        plate held dark and the wait there for its relight, without which, while a frontier is left, the senses do not
        show that plate; with tutor, hiding every one, the teacher explores (see step and teach; planner2d's
        --dark-lasts; experiment 152; None: they always do). patience: (metres, plates): once the memory knows that
        many plates, after more than that many metres walked for the frontier since it last learnt a plate, the
        frontier's senses go quiet, as when none is left, until it learns another (see step; planner2d's
        --explore-patience; experiment 153; None: never). early: the seconds (at least 0) after which a plate the
        memory holds dark may have relit: its battery lasting the walk to and the wait at none it holds dark, the
        senses show the nearest held dark that long or longer, hungry or not (see step; planner2d's --dark-early;
        experiment 164; None: they never do). last: lying on a plate the memory holds dark whose relight it expects
        after the battery runs out lying, once the battery lasts the walk to the plate held dark whose relight it
        expects soonest (sooner than its own) with less than this to spare (a share of a battery, at least 0), the
        senses show that plate, till the robot lies down again or a plate held lit is shown: the teacher's last walk
        (see step; planner2d's --dark-last; experiment 199; None: never). last_relight: with last, the seconds (at
        least 0) after the memory found a plate dark at which the last walk takes it to relight, its own (whether to
        set out at all) and those it may walk to, rather than at the memory's wait (see step; planner2d's
        --dark-last-relight; experiment 203; None: the memory's). know_relight: an oracle, the memory holds each
        plate it knows that is truly dark till its true relight (the world's truth's relight), and of those lit keeps
        its own hold (see step; planner2d's --know-relight; experiment 206). dark_lying: the memory finds a plate
        dark by its tag unseen there only lying on it (see step; planner2d's --dark-lying; experiment 250).
        map_forget: the time constant (s) with which every cell of the map fades toward unknown, at most every
        FORGET_EVERY s, so the walls mapped where its told position has drifted since go unless seen again (the
        week-long lives of experiment 240; planner2d's --map-forget; experiment 251; None: it never forgets). fallback:
        with free, once no frontier can be reached over the floor the map holds free, the frontier is the one reached
        over the cells it does not hold free too (see reach; planner2d's --frontier-fallback; experiment 166).
        lit_explore: with the frontier senses,
        the battery to spare (at least 0) over the walk to the frontier as the crow flies, with which, while a
        frontier is left, the senses do not show the plates held lit: fed, the teacher explores (see step;
        planner2d's --lit-explore; experiment 167;
        None: they always do). border: with reach, a block's cells not looked at beside a block looked at less than
        UNLOOKED of are frontier too, though their own block is looked at enough (see reach; planner2d's
        --frontier-border; issue 58). renew: with reach, (seconds, battery): with no frontier left to reach while
        its memory knows fewer plates than its flat has (forage2d.run's truth: the tags present, as its owner would
        tell it) and its battery at least battery, it forgets the floor it has looked at and looks at it all again, at
        most once every seconds; the frontier it then has goes quiet while its battery is below battery and once it
        knows every plate (see step; planner2d's --frontier-renew; experiment 171; None: it never does). reopen:
        with renew, it forgets only how much of each block it has looked at, not the floor itself (see step;
        planner2d's --frontier-reopen; experiment 171). renew_way: with renew, the battery to spare (0 to 1) over the
        walk to the renewed frontier and on to the plate held lit nearest it, as the crow flies, without which that
        frontier goes quiet, as it does with none held lit (see step; planner2d's --frontier-renew-way; experiment
        175; None: it never does)."""
        if unknown < 1:
            raise ValueError(f"the way's unknown cost must be at least 1 (a free step's), not {unknown}")
        if map_forget is not None and not map_forget > 0:
            raise ValueError(f"the map's forgetting time constant must be above 0 s, not {map_forget}")
        if free and not reach:
            raise ValueError("the frontier over the free floor (--frontier-free) is the frontier along the way's "
                             "(--frontier-reach)")
        if border and not reach:
            raise ValueError("the frontier at an open block's border (--frontier-border) is the frontier along the "
                             "way's (--frontier-reach)")
        if renew is not None and not (reach and renew[0] >= 0 and 0 <= renew[1] <= 1):
            raise ValueError("the frontier renewed (--frontier-renew) is the frontier along the way's "
                             f"(--frontier-reach), at least 0 s apart and with a battery of 0 to 1, not {renew}")
        if reopen and renew is None:
            raise ValueError("the frontier reopened (--frontier-reopen) is the frontier renewed (--frontier-renew)")
        if renew_way is not None and not (renew is not None and 0 <= renew_way <= 1):
            raise ValueError("the way spared to the renewed frontier (--frontier-renew-way) is the frontier renewed's "
                             f"(--frontier-renew), with a battery of 0 to 1, not {renew_way}")
        if fallback and not free:
            raise ValueError("the frontier's fallback (--frontier-fallback) is the frontier over the free floor's "
                             "(--frontier-free)")
        if face and not reach:
            raise ValueError("the faced-wall frontier (--frontier-face) is the frontier along the way's "
                             "(--frontier-reach)")
        if face_price < 0 or (face_price > 0 and not face):
            raise ValueError(f"the viewpoints' price (--face-price) is the faced-wall frontier's (--frontier-face), "
                             f"at least 0, not {face_price}")
        if face_until is not None and not (face and face_until >= 1):
            raise ValueError(f"the plates the viewpoints are sought until (--face-until) are the faced-wall "
                             f"frontier's (--frontier-face), at least 1, not {face_until}")
        if face_way is not None and not (face and 0 <= face_way <= 1):
            raise ValueError(f"the way spared to a viewpoint (--face-way) is the faced-wall frontier's "
                             f"(--frontier-face), with a battery of 0 to 1, not {face_way}")
        if glance is not None and not (reach and not hand and glance >= 1):
            raise ValueError(f"the glance (--glance) is the frontier along the way's (--frontier-reach), not the hand "
                             f"rules', while fewer than at least 1 plate are known, not {glance}")
        if glance_every < 0 or (glance_every > 0 and glance is None):
            raise ValueError(f"the metres walked between sweeps of glances (--glance-every) are the glance's "
                             f"(--glance), at least 0, not {glance_every}")
        if depth < 0 or (depth > 0 and not occlude):
            raise ValueError(f"the look's depth past a wall (--occlude-depth) is the occluded look's (--occlude), at "
                             f"least 0, not {depth}")
        if known and depth <= 0:
            raise ValueError("the look past a wall over the cells the map knows (--occlude-known) is the look that "
                             "goes on past the wall's (--occlude-depth above 0)")
        if through < 0 or (through > 0 and (not known or through > depth)):
            raise ValueError(f"the look through a wall (--occlude-wall) is the look past it over the cells the map "
                             f"knows (--occlude-known), at least 0 and at most its depth, not {through}")
        if camera_margin < 0:
            raise ValueError(f"the camera's margin (--camera-margin) is at least 0, not {camera_margin}")
        if look_reach is not None and not 0 < look_reach <= forage2d.TAG_REACH:
            raise ValueError(f"the reach the brain takes the tags to be read within (--look-reach) is above 0 and at "
                             f"most the look's own, {forage2d.TAG_REACH} m (forage2d.TAG_REACH), not {look_reach}")
        if relight < 0 or (relight > 0 and explore is None and dark_fed is None):
            raise ValueError(f"the plate held dark cheapest to eat from (--dark-relight) is shown by the senses that "
                             f"show the plates held dark (--dark-below, --dark-fed), at least 0, not {relight}")
        if afford and not relight:
            raise ValueError("the nearest plate held dark the battery lasts the walk to and the wait at (--dark-afford) "
                             "is chosen by the cost of each (--dark-relight)")
        if reserve is not None and (reserve < 0 or dark_fed is None or relight):
            raise ValueError(f"the battery to spare over the walk to the nearest plate held dark and the wait there "
                             f"(--dark-reserve) moves the battery below which the senses show the plates held dark "
                             f"(--dark-fed), not with the cheapest of them (--dark-relight), at least 0, not {reserve}")
        if lit_afford is not None and lit_afford < 0:
            raise ValueError(f"the battery to spare over a walk to a plate held lit (--lit-afford) is at least 0, not "
                             f"{lit_afford}")
        if walk_gain is not None and not walk_gain > 0:
            raise ValueError(f"the forward gain the walks' prices are for (--walk-gain) is above 0, not {walk_gain}")
        if lit_price is not None and not (lit_afford is not None and lit_price > 0):
            raise ValueError(f"the price of a metre walked to a plate held lit (--lit-afford-price) is --lit-afford's, "
                             f"above 0 s of lying, not {lit_price}")
        if dark_hold is not None and not dark_hold > 0:
            raise ValueError(f"the memory's first hold of a plate dark (--dark-hold) is above 0 s, not {dark_hold}")
        if early is not None and not early >= 0:
            raise ValueError(f"the seconds after which a plate held dark may have relit (--dark-early) are at least "
                             f"0, not {early}")
        if last is not None and not last >= 0:
            raise ValueError(f"the battery to spare below which a last walk sets out (--dark-last) is at least 0, not "
                             f"{last}")
        if last_relight is not None and not (last is not None and last_relight >= 0):
            raise ValueError(f"the seconds after a miss at which the last walk takes a plate to relight "
                             f"(--dark-last-relight) are the last walk's (--dark-last), at least 0, not {last_relight}")
        if reserve_any is not None and not reserve_any >= 0:
            raise ValueError(f"the battery to spare over the walk to the nearest plate held dark and the wait there, "
                             f"at any count of plates known (--dark-reserve-any), is at least 0, not {reserve_any}")
        if patience is not None and (len(patience) != 2 or patience[0] < 0 or patience[1] < 0):
            raise ValueError(f"the explorer's patience (--explore-patience) is metres and plates, each at least 0, "
                             f"not {patience}")
        if lasts is not None and (lasts < 0 or (explore is None and dark_fed is None)):
            raise ValueError(f"the battery to spare over the walk to a plate held dark and the wait there "
                             f"(--dark-lasts) hides plates from the senses that show the plates held dark "
                             f"(--dark-below, --dark-fed), at least 0, not {lasts}")
        params = np.asarray(params, float)
        self.copies, self.life, self.walls, self.clean = copies, life, walls, clean
        n = len(params)
        self.rules = np.ascontiguousarray(params) if hand else np.zeros((n, 0))
        self.pupil = rules is not None or tutor
        if rules is not None:
            self.rules = np.ascontiguousarray(rules, float)
        if hand:
            params = np.zeros((n, planner2d.reflex_size(frontier=True)))
        self.frontier, self.path, self.forgetting, hidden, self.near, self.sleep, self.plates = planner2d.layout(
            params.shape[1], hidden, charged)
        if charged and not self.sleep:
            raise ValueError("the charge since lying down comes with the sleep senses")
        if dark_idle and not self.frontier:
            raise ValueError("the plates held dark shown once no frontier is left (--dark-idle) come with the frontier "
                             "senses")
        if face and not self.frontier:
            raise ValueError("the faced-wall frontier (--frontier-face) comes with the frontier senses")
        if glance is not None and not self.frontier:
            raise ValueError("the glance (--glance) comes with the frontier senses")
        if pan is not None and not (0 < pan <= math.degrees(forage2d.PAN_LIMIT) + 1e-9 and self.sleep
                                    and glance is None):
            raise ValueError(f"the camera's pan (--pan) is above 0 and at most "
                             f"{math.degrees(forage2d.PAN_LIMIT):.0f} degrees, with the sleep senses (its turn follows "
                             f"the wish to lie) and without the glance (which turns the body to the walls for the "
                             f"camera looking ahead), not {pan}")
        self.pan = 0.0 if pan is None else math.radians(pan)
        if patience is not None and not self.frontier:
            raise ValueError("the explorer's patience (--explore-patience) comes with the frontier senses")
        if lit_explore is not None and not (lit_explore >= 0 and self.frontier):
            raise ValueError(f"the battery to spare over the walk to the frontier (--lit-explore) is at least 0 and "
                             f"comes with the frontier senses, not {lit_explore}")
        if lasts is not None and not self.frontier:
            raise ValueError("the plates held dark hidden while a frontier is left (--dark-lasts) come with the "
                             "frontier senses")
        self.regrow = np.full(n, 60 * math.log1p(math.exp(0.0)))
        self.growth = np.zeros(n)
        if self.forgetting:
            self.regrow = 60 * np.logaddexp(0.0, params[:, -2])
            self.growth = params[:, -1].copy()
            params = params[:, :-planner2d.FORGET_PARAMETERS]
        if dark_hold is not None:
            self.regrow = dark_hold / np.exp(np.minimum(self.growth, GROWTH_LIMIT))
        inputs = (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS * self.frontier +
                  planner2d.PATH_INPUTS * self.path + planner2d.NEAR_INPUTS * self.near +
                  planner2d.SLEEP_INPUTS * self.sleep + planner2d.KNOWN_INPUTS * self.plates +
                  planner2d.CHARGED_INPUTS * charged)
        k = hidden * (inputs + hidden)
        self.w_in = np.ascontiguousarray(params[:, :k].reshape(n, hidden, inputs + hidden))
        self.w_out = np.ascontiguousarray(params[:, k:].reshape(n, 3 + self.sleep, hidden + 1))
        self.model = tuple(np.ascontiguousarray(getattr(model, key).cpu().numpy(), float) for key in
                           ("w1", "b1", "w2", "b2", "w3", "b3", "x_mean", "x_std", "y_mean", "y_std"))
        self.grid, self.looked = np.zeros((n, GRID * GRID)), np.zeros((n, GRID * GRID))
        self.map_forget, self.forgot = map_forget, -np.inf
        self.counts = np.zeros((n, BLOCKS * BLOCKS))
        self.food, self.known = np.zeros((n, TAG_LIMIT, 3)), np.zeros((n, TAG_LIMIT), bool)
        self.until, self.misses = np.zeros((n, TAG_LIMIT)), np.zeros((n, TAG_LIMIT))
        self.unseen, self.charged, self.since = np.zeros(n), np.zeros(n), np.zeros(n)
        self.gain_sums = np.full((n, 2, 3), PRIOR)
        self.previous, self.h = np.zeros((n, 3)), np.zeros((n, hidden))
        self.last_pos, self.last_heading, self.expected = np.zeros((n, 2)), np.zeros(n), np.zeros((n, 3))
        self.battery = np.zeros(n)
        fed_below, fed_known = (0.0, 0) if dark_fed is None else dark_fed
        self.flags = np.array([0, 0, 0, int(occlude), 0, int(cone), int(wall), max(int(dark_after), 1), int(emptied),
                               int(margin), int(unknown), 0 if explore is None else round(1000 * explore),
                               round(1000 * turn), round(1000 * fed_below), round(fed_known), int(keep_relight),
                               int(reach) + int(free) + int(fallback), int(charged), round(depth / (CELL / 2)), int(known),
                               round(through / (CELL / 2)), round(1000 * camera_margin), round(1000 * relight),
                               round(life / forage2d.LYING_DRAIN) if afford else 0,
                               -1 if reserve is None else round(1000 * reserve),
                               -1 if lit_afford is None else round(1000 * lit_afford),
                               round(life / forage2d.LYING_DRAIN), int(dark_idle), int(face),
                               -1 if face_price == np.inf else round(1000 * face_price),
                               -1 if lasts is None else round(1000 * lasts),
                               -1 if patience is None else round(1000 * patience[0]),
                               0 if patience is None else round(patience[1]),
                               -1 if early is None else round(early),
                               -1 if lit_explore is None else round(1000 * lit_explore), int(border),
                               -1 if renew is None else round(renew[0]),
                               0 if renew is None else round(1000 * renew[1]), int(reopen),
                               0 if lit_price is None else round(1000 * lit_price),
                               -1 if renew_way is None else round(1000 * renew_way),
                               -1 if face_until is None else round(face_until),
                               -1 if face_way is None else round(1000 * face_way), int(look_near),
                               0 if walk_gain is None else round(1000 * walk_gain),
                               -1 if glance is None else round(glance), round(1000 * glance_every),
                               -1 if look_reach is None else round(1000 * look_reach),
                               -1 if last is None else round(1000 * last),
                               -1 if last_relight is None else round(last_relight),
                               -1 if reserve_any is None else round(1000 * reserve_any), int(know_relight),
                               int(STICKY_WALLS), int(dark_lying)],
                              np.int64)
        self.command = np.zeros((n, 3 + self.sleep))
        self.lead, self.taught, self.sensed = np.ones(n, bool), np.zeros((n, 3 + self.sleep)), np.zeros((n, inputs))
        self.noise = np.zeros((n, 3 + self.sleep))
        self.goal = np.full((n, 2), np.nan)
        self.aim = np.tile([np.nan, np.nan, AIM_NONE], (n, 1))
        self.tutor = (tutor_state(n, explore, until, fed, fed_until, wait, hold, stay, wait_far, lie_within) if tutor
                      else np.zeros((n, 0)))
        self.surface = np.zeros((n, 0), np.bool_)
        self.faced = np.zeros((n, GRID * GRID if face or glance is not None else 0), np.uint8)
        self.explored = np.zeros((n, 3))
        self.explored[:, 2] = np.inf
        self.renew = np.tile([0.0, -np.inf, 0.0], (n, 1))
        # Each robot's last frontier found (reach_kept), kept while nothing reach reads changes: whoever writes the
        # maps (grid, looked, counts) between decisions clears it (kept[:] = 0).
        self.kept = np.zeros((n, 2, 5))
        if tutor and not (self.frontier and self.path and self.near and self.sleep and self.rules.shape[1] == 0):
            raise ValueError("the digest teacher reads the frontier, the way, the plate near and the sleep, alone")

    def remark(self, o):
        """A dark mat seen (forage2d.MATS_DARK): a plate it knows is marked again where it is seen, as step marks a lit
        one, its state kept."""
        which = np.asarray(o["mat_which"], np.int64)
        pos, heading = np.asarray(o["pos"], float), np.asarray(o["heading"], float)
        for r in np.flatnonzero(which >= 0):
            k = min(which[r], TAG_LIMIT - 1)
            if not self.known[r, k]:
                continue
            eye = pos[r] + CAMERA_X * np.array([math.cos(heading[r]), math.sin(heading[r])])
            angle = heading[r] + o["mat_bearing"][r]
            self.food[r, k, :2] = eye + o["mat_distance"][r] * np.array([math.cos(angle), math.sin(angle)])

    def __call__(self, o):
        if POSE_FIX:
            if getattr(self, "pose_fix", None) is None:
                from spider.pose_fix import PoseFix
                self.pose_fix = PoseFix(len(self.h), shift=POSE_FIX in (2, 7), anchor=POSE_FIX in (3, 6),
                                        kalman=POSE_FIX in (4, 6, 7), still=POSE_FIX == 5,
                                        kinds=POSE_FIX == 8, scale=POSE_FIX == 9)
            o = self.pose_fix(o, self)
        if "mat_which" in o:
            self.remark(o)
        f = lambda key, kind=float: np.ascontiguousarray(o[key], kind)
        if not self.flags[1] and self.walls:
            know_walls(self.grid, np.ascontiguousarray(o["truth"]["centres"], float),
                       np.ascontiguousarray(o["truth"]["radii"], float))
        if not self.flags[1] and self.clean:
            self.surface = on_surfaces(np.ascontiguousarray(o["truth"]["centres"], float),
                                       np.ascontiguousarray(o["truth"]["radii"], float))
        if not self.flags[1] and self.flags[36] >= 0:
            from spider import flat
            self.renew[:, 0] = flat.present(np.asarray(o["truth"]["tags"], float)).sum(axis=1)
        if not self.flags[1] and "known" in o:
            # The tags it knows from the start (forage2d.run's known): their plates, as if it had just seen them.
            truth, known = o["truth"], np.asarray(o["known"], bool)
            for t in range(known.shape[1]):
                k, rows = min(t, TAG_LIMIT - 1), known[:, t]
                self.food[rows, k, :2] = truth["dock"][rows, t]
                self.food[rows, k, 2] = np.arctan2(-truth["normals"][rows, t, 1], -truth["normals"][rows, t, 0])
                self.known[rows, k] = True
        self.flags[2] = o.get("vanishes", True)
        self.flags[4] = o.get("walls_near", False)
        if self.map_forget is not None:
            now = float(o["time"])
            if now < self.forgot or not np.isfinite(self.forgot):
                self.forgot = now
            elif now - self.forgot >= FORGET_EVERY:
                self.grid *= math.exp(-(now - self.forgot) / self.map_forget)
                self.kept[:, :, 0] = 0.0
                self.forgot = now
        relight = np.zeros((len(self.h), 0))
        if self.flags[51] == 1:
            truth = np.asarray(o["truth"]["relight"], float)
            relight = np.zeros((len(self.h), TAG_LIMIT))
            relight[:, :min(truth.shape[1], TAG_LIMIT)] = truth[:, :TAG_LIMIT]
        step(float(o["time"]), f("pos"), f("heading"), f("temperature"), f("overheated"), f("reading"),
             f("battery"), f("seen"), f("bearing"), f("distance"), f("which", np.int64), f("normal"),
             f("alive", bool), self.grid, self.looked, self.counts, self.food, self.known, self.until, self.misses,
             self.unseen, self.charged, self.regrow, self.growth, self.gain_sums, self.previous, self.h, self.last_pos,
             self.last_heading, self.expected, self.battery, self.flags, self.w_in, self.w_out, self.frontier,
             self.path, self.rules, *self.model,
             self.command, self.pupil, self.lead, self.taught, self.sensed, float(o.get("dock_out", APPROACH)), self.near,
             self.sleep, f("asleep") if "asleep" in o else np.zeros(len(self.h)),
             f("charging") if "charging" in o else np.zeros(len(self.h)),
             f("walls") if "walls" in o else np.zeros((len(self.h), 0)), self.noise, self.tutor, self.surface,
             self.goal, self.since, self.aim, self.faced, self.explored, self.renew, self.kept,
             f("pan") if "pan" in o else np.zeros(len(self.h)), relight)
        self.flags[:2] = 1
        if self.pan > 0:
            return np.concatenate([self.command, self.panned(o)[:, None]], axis=1)
        return self.command.copy()

    def panned(self, o):
        """The camera's turn off the body's heading for the next look (see pan): ahead, to the left, ahead and to the
        right in turn, a decision each, while awake and farther than PAN_NEAR from every plate the memory knows;
        else ahead."""
        sweep = (0.0, 1.0, 0.0, -1.0)[(round(float(o["time"]) / world2d.DECIDE) + 1) % 4]
        if sweep == 0.0:
            return np.zeros(len(self.h))
        d = np.linalg.norm(self.food[:, :, :2] - np.asarray(o["pos"], float)[:, None], axis=2)
        near = (self.known & (d < PAN_NEAR)).any(axis=1)
        lying = (self.command[:, 3] > 0) | (np.asarray(o.get("asleep", np.zeros(len(self.h))), float) > 0)
        return np.where(near | lying, 0.0, sweep * self.pan)
