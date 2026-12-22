"""
The flat world's hot loops (world2d's physics and sonar, forage2d's camera) compiled with numba. They do exactly what
the numpy code does, step for step (the random numbers stay in numpy), but a step of a few hundred discs is a few tight
loops instead of dozens of small numpy calls, whose overhead was most of an episode's time. world2d and forage2d use
them when numba is installed (not on the robot) and fall back to numpy otherwise.
"""
import math

import numpy as np
from numba import njit, prange

from spider.world2d import (BACK, DT, FORWARD, RADIUS, SIDE, SIDE_DRIFT_TURN, SONAR_MAX, SONAR_X, TURN,
                            TURN_DRIFT_SIDE)

JIT = dict(cache=True, error_model="numpy", fastmath=False)
# The robots are independent: their loop runs on numba's threads (planner2d's --threads), with the same results. A
# flat's thousand posts made these loops most of an episode's time (experiment 72).
PARALLEL = dict(JIT, parallel=True)
# The posts' grid (see grid): each cell GRID_CELL wide lists the posts reaching into it, and a disc or a ray looks only
# at the posts of the cells it is in or passes over, not at a flat's thousand (they were still 40 % of an episode's
# time, 2026-12-22). A post is listed PAD beyond its circle and a lookup reaches PAD further than it needs, so rounding
# leaves none out: the results are the same bits as with every post looked at (a grid of one cell). A ray goes on to
# the next cell until it is RAY_PAST beyond its nearest hit so far.
GRID_CELL = 0.25
GRID_MOST = 512
PAD = 1e-6
RAY_PAST = 1e-9


def grid(half, centres, radii, cell=GRID_CELL):
    """The posts' grid the kernels take, (start, items, rows, edge, cell, size): size x size cells cell wide from -edge
    (x along the first index); robot i's posts (radius > 0) reaching into cell (a, b), in their order, are
    items[rows[i], start[rows[i], a * size + b]:start[rows[i], a * size + b + 1]]. Robots with the same posts share a
    row. The grid holds the arenas and every post. With cell None: one cell holding every post, as if no grid."""
    centres, radii = np.asarray(centres), np.asarray(radii)
    up = radii > 0
    edge = float(np.max(half, initial=0.0))
    if up.any():
        edge = max(edge, float((np.abs(centres[up]) + radii[up][:, None]).max()))
    edge += 1.0
    size = 1 if cell is None else min(int(math.ceil(2 * edge / cell)), GRID_MOST)
    keys, rows = {}, np.empty(len(radii), np.int32)
    for i in range(len(radii)):
        rows[i] = keys.setdefault((centres[i].tobytes(), radii[i].tobytes()), len(keys))
    first = np.unique(rows, return_index=True)[1]
    start, items = fill(centres[first], radii[first], edge, 2 * edge / size, size)
    return start, items, rows, edge, 2 * edge / size, size


@njit(**JIT)
def span(x, reach, edge, cell, size):
    """The grid's cells along one axis from x - reach to x + reach (lo > hi: none)."""
    return max(int(math.floor((x - reach + edge) / cell)), 0), min(int(math.floor((x + reach + edge) / cell)), size - 1)


@njit(**JIT)
def fill(centres, radii, edge, cell, size):
    """grid's start and items for these rows of posts."""
    rows, m = radii.shape
    start = np.zeros((rows, size * size + 1), np.int32)
    for i in range(rows):
        for k in range(m):
            if radii[i, k] > 0:
                a0, a1 = span(centres[i, k, 0], radii[i, k] + PAD, edge, cell, size)
                b0, b1 = span(centres[i, k, 1], radii[i, k] + PAD, edge, cell, size)
                for a in range(a0, a1 + 1):
                    for b in range(b0, b1 + 1):
                        start[i, a * size + b + 1] += 1
        for c in range(size * size):
            start[i, c + 1] += start[i, c]
    items = np.empty((rows, start[:, -1].max() if rows else 0), np.int32)
    at = np.empty(size * size, np.int32)
    for i in range(rows):
        at[:] = start[i, :-1]
        for k in range(m):
            if radii[i, k] > 0:
                a0, a1 = span(centres[i, k, 0], radii[i, k] + PAD, edge, cell, size)
                b0, b1 = span(centres[i, k, 1], radii[i, k] + PAD, edge, cell, size)
                for a in range(a0, a1 + 1):
                    for b in range(b0, b1 + 1):
                        items[i, at[a * size + b]] = k
                        at[a * size + b] += 1
    return start, items


@njit(**JIT)
def first_inside(start, items, row, centres, radii, i, x, y, edge, cell, size):
    """The first post (in their order; m: none) robot i's disc at (x, y) is inside: what world2d.Discs.move pushes it
    out of."""
    first = centres.shape[1]
    a0, a1 = span(x, RADIUS + PAD, edge, cell, size)
    b0, b1 = span(y, RADIUS + PAD, edge, cell, size)
    for a in range(a0, a1 + 1):
        for b in range(b0, b1 + 1):
            for p in range(start[row, a * size + b], start[row, a * size + b + 1]):
                k = items[row, p]
                if k >= first:
                    break
                r = radii[i, k]
                dx, dy = x - centres[i, k, 0], y - centres[i, k, 1]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < RADIUS + r and r > 0:
                    first = k
                    break
    return first


@njit(**JIT)
def any_within(start, items, row, centres, radii, i, x, y, gap, edge, cell, size):
    """Whether any of robot i's posts' edges is nearer (x, y) than gap."""
    a0, a1 = span(x, gap + PAD, edge, cell, size)
    b0, b1 = span(y, gap + PAD, edge, cell, size)
    for a in range(a0, a1 + 1):
        for b in range(b0, b1 + 1):
            for p in range(start[row, a * size + b], start[row, a * size + b + 1]):
                k = items[row, p]
                if radii[i, k] > 0:
                    dx, dy = x - centres[i, k, 0], y - centres[i, k, 1]
                    if math.sqrt(dx * dx + dy * dy) - radii[i, k] < gap:
                        return True
    return False


@njit(**JIT)
def leaves(a, d, o, edge, cell):
    """When a ray from o going d (along one axis) leaves the grid's cell a that way (inf: never)."""
    if d > 0:
        return ((a + 1) * cell - edge - o) / d
    if d < 0:
        return (a * cell - edge - o) / d
    return np.inf


@njit(**JIT)
def nearest_post(start, items, row, centres, radii, i, ox, oy, d0, d1, best, until, edge, cell, size):
    """best, or the nearest hit (sonar's) of the ray from (ox, oy) along the unit (d0, d1) on robot i's posts if
    nearer; posts hit only beyond until may be left out."""
    a, b = int(math.floor((ox + edge) / cell)), int(math.floor((oy + edge) / cell))
    inside = 0 <= a < size and 0 <= b < size
    na, nb = leaves(a, d0, ox, edge, cell), leaves(b, d1, oy, edge, cell)
    first, last = 0, centres.shape[1]
    if inside:
        first, last = start[row, a * size + b], start[row, a * size + b + 1]
    while True:
        for p in range(first, last):
            k = items[row, p] if inside else p
            px, py = ox - centres[i, k, 0], oy - centres[i, k, 1]
            q = d0 * px + d1 * py
            r = radii[i, k]
            disc = q * q - ((px * px + py * py) - r * r)
            t = -q - math.sqrt(max(disc, 0.0))
            if disc > 0 and t > 0 and r > 0:
                best = min(best, t)
        if not inside:
            return best
        if na < nb:
            out, a = na, a + (1 if d0 > 0 else -1)
            na = leaves(a, d0, ox, edge, cell)
        else:
            out, b = nb, b + (1 if d1 > 0 else -1)
            nb = leaves(b, d1, oy, edge, cell)
        if out > min(best, until) + RAY_PAST or not (0 <= a < size and 0 <= b < size):
            return best
        first, last = start[row, a * size + b], start[row, a * size + b + 1]


@njit(**JIT)
def hidden(start, items, row, centres, radii, i, ex, ey, vx, vy, distance, edge, cell, size):
    """Whether the line of sight from (ex, ey) to (ex + vx, ey + vy), distance long, passes through one of robot i's
    posts (forage2d.camera)."""
    a, b = int(math.floor((ex + edge) / cell)), int(math.floor((ey + edge) / cell))
    inside = 0 <= a < size and 0 <= b < size and distance > PAD
    d0, d1 = vx / max(distance, PAD), vy / max(distance, PAD)
    na, nb = leaves(a, d0, ex, edge, cell), leaves(b, d1, ey, edge, cell)
    first, last = 0, centres.shape[1]
    if inside:
        first, last = start[row, a * size + b], start[row, a * size + b + 1]
    while True:
        for p in range(first, last):
            k = items[row, p] if inside else p
            if radii[i, k] > 0:
                t = ((centres[i, k, 0] - ex) * vx + (centres[i, k, 1] - ey) * vy) / max(distance ** 2, 1e-9)
                t = min(max(t, 0.0), 1.0)
                dx = ex + t * vx - centres[i, k, 0]
                dy = ey + t * vy - centres[i, k, 1]
                if math.sqrt(dx * dx + dy * dy) < radii[i, k]:
                    return True
        if not inside:
            return False
        if na < nb:
            out, a = na, a + (1 if d0 > 0 else -1)
            na = leaves(a, d0, ex, edge, cell)
        else:
            out, b = nb, b + (1 if d1 > 0 else -1)
            nb = leaves(b, d1, ey, edge, cell)
        if out > distance + RAY_PAST or not (0 <= a < size and 0 <= b < size):
            return False
        first, last = start[row, a * size + b], start[row, a * size + b + 1]


@njit(**PARALLEL)
def move(command, velocity, heading, pos, gains, drift, lag, skew, half, centres, radii, margin, impact, start, items,
         rows, grid_edge, grid_cell, size):
    """world2d.Discs.move in place on velocity, heading, pos and impact (lag: n, skew: n x 2); returns which discs
    touched something. start to size: the posts' grid (see grid), as in every kernel here."""
    n, m = len(pos), centres.shape[1]
    touched = np.zeros(n, np.bool_)
    for i in prange(n):
        turn, forward, side = command[i, 0], command[i, 1], command[i, 2]
        target = (turn * TURN, (FORWARD if forward > 0 else BACK) * forward, side * SIDE)
        # The drift is the gait's (see world2d.Discs.move): at any command, growing only off the other axes.
        cross = (1 + TURN_DRIFT_SIDE * abs(side), 1.0, 1 + SIDE_DRIFT_TURN * abs(turn))
        for a in range(3):
            velocity[i, a] += (target[a] * gains[i, a] + drift[i, a] * cross[a] - velocity[i, a]) * (DT / lag[i])
        velocity[i, 0] += (skew[i, 0] * abs(turn) + skew[i, 1] * max(forward, 0.0)) * (DT / lag[i])
        heading[i] = heading[i] + velocity[i, 0] * DT
        c, s = math.cos(heading[i]), math.sin(heading[i])
        v1, v2 = velocity[i, 1], velocity[i, 2]
        vx, vy = c * v1 - s * v2, s * v1 + c * v2
        x = pos[i, 0] + DT * vx
        y = pos[i, 1] + DT * vy
        impact[i] = -1.0
        k = first_inside(start, items, rows[i], centres, radii, i, x, y, grid_edge, grid_cell, size)
        if k < m:
            r = radii[i, k]
            dx, dy = x - centres[i, k, 0], y - centres[i, k, 1]
            d = max(math.sqrt(dx * dx + dy * dy), 1e-9)
            impact[i] = max(0.0, -(vx * dx + vy * dy) / d)
            x = centres[i, k, 0] + dx / d * (RADIUS + r)
            y = centres[i, k, 1] + dy / d * (RADIUS + r)
            touched[i] = True
        limit = half[i] - RADIUS
        cx, cy = min(max(x, -limit), limit), min(max(y, -limit), limit)
        if cx != x or cy != y:
            touched[i] = True
            into = max(vx if x > limit else -vx if x < -limit else 0.0, vy if y > limit else -vy if y < -limit else 0.0)
            impact[i] = max(impact[i], into, 0.0)
        pos[i, 0], pos[i, 1] = cx, cy
        if margin > 0:
            near = any_within(start, items, rows[i], centres, radii, i, cx, cy, RADIUS + margin, grid_edge, grid_cell,
                              size)
            if near or max(abs(cx), abs(cy)) > half[i] - RADIUS - margin:
                touched[i] = True
    return touched


@njit(**PARALLEL)
def sonar(pos, heading, half, centres, radii, spread, start, items, rows, grid_edge, grid_cell, size):
    """world2d.sonar's nearest hit of the rays (before noise and lost echoes)."""
    n = len(pos)
    best = np.full(n, SONAR_MAX)
    for i in prange(n):
        ox = pos[i, 0] + SONAR_X * math.cos(heading[i])
        oy = pos[i, 1] + SONAR_X * math.sin(heading[i])
        origin = (ox, oy)
        for side in (-1.0, 0.0, 1.0):
            ray = side * spread[i]
            d = (math.cos(heading[i] + ray), math.sin(heading[i] + ray))
            for axis in range(2):
                t = (np.sign(d[axis]) * half[i] - origin[axis]) / d[axis]
                best[i] = min(best[i], t if t > 0 else SONAR_MAX)
            best[i] = nearest_post(start, items, rows[i], centres, radii, i, ox, oy, d[0], d[1], best[i], SONAR_MAX,
                                   grid_edge, grid_cell, size)
    return best


@njit(**JIT)
def field_at(field, s, x, y, extent, cell):
    """forage2d.CameraErrors.at for one point (x, y) of seed s's field, step for step."""
    u0, u1 = (x + extent) / cell, (y + extent) / cell
    top = field.shape[1] - 2
    i0, i1 = min(max(int(math.floor(u0)), 0), top), min(max(int(math.floor(u1)), 0), top)
    f0, f1 = min(max(u0 - i0, 0.0), 1.0), min(max(u1 - i1, 0.0), 1.0)
    w0, w1, w2, w3 = (1 - f0) * (1 - f1), f0 * (1 - f1), (1 - f0) * f1, f0 * f1
    v = (w0 * field[s, i0, i1] + w1 * field[s, i0 + 1, i1] + w2 * field[s, i0, i1 + 1]
         + w3 * field[s, i0 + 1, i1 + 1])
    return v / math.sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3)


@njit(**PARALLEL)
def walls(pos, heading, half, centres, radii, angles, z, noise, reach, cos, sin, error, miss, extent, cell, bias,
          place, frame, sure, miss_below, start, items, rows, grid_edge, grid_cell, size):
    """forage2d.wall_ranges before its clip, all rays in one loop: each ray (angles off the heading) as sonar's
    with no spread, off by noise of it, with z (rays x n) the normal numbers drawn for it; given CameraErrors' fields
    error and miss (else empty), as CameraErrors.read at the hit, whose cos and sin (rays x n) are numpy's."""
    n, rays = len(pos), len(angles)
    out = np.empty((n, rays))
    for i in prange(n):
        for q in range(rays):
            h = heading[i] + angles[q]
            ox = pos[i, 0] + SONAR_X * math.cos(h)
            oy = pos[i, 1] + SONAR_X * math.sin(h)
            origin = (ox, oy)
            d = (math.cos(h), math.sin(h))
            best = SONAR_MAX
            for axis in range(2):
                t = (np.sign(d[axis]) * half[i] - origin[axis]) / d[axis]
                best = min(best, t if t > 0 else SONAR_MAX)
            # Below reach the ray's nearest hit counts; beyond, only that it is beyond.
            best = nearest_post(start, items, rows[i], centres, radii, i, ox, oy, d[0], d[1], best, reach, grid_edge,
                                grid_cell, size)
            if error.shape[0] == 0:
                out[i, q] = best * (1 + noise * z[q, i]) if best < reach else reach
                continue
            along = min(best, reach)
            hx, hy = pos[i, 0] + along * cos[q, i], pos[i, 1] + along * sin[q, i]
            s = i % error.shape[0]
            off = bias + place * field_at(error, s, hx, hy, extent, cell) + frame * z[q, i]
            missed = best >= sure and field_at(miss, s, hx, hy, extent, cell) < miss_below
            out[i, q] = best * (1 + off) if best < reach and not missed else reach
    return out


@njit(**PARALLEL)
def camera(pos, heading, centres, radii, tags, normals, gone, chance, camera_x, field, reach, slant, miss, start, items,
           rows, grid_edge, grid_cell, size):
    """forage2d.camera with chance (n x tags) the uniform numbers it draws for missed sightings."""
    n, f = len(pos), tags.shape[1]
    seen = np.zeros(n, np.bool_)
    bearing_out, distance_out, which = np.zeros(n), np.zeros(n), np.full(n, -1)
    for i in prange(n):
        ex = pos[i, 0] + camera_x * math.cos(heading[i])
        ey = pos[i, 1] + camera_x * math.sin(heading[i])
        nearest, best = 0, np.inf
        for j in range(f):
            vx, vy = tags[i, j, 0] - ex, tags[i, j, 1] - ey
            distance = math.sqrt(vx * vx + vy * vy)
            bearing = (math.atan2(vy, vx) - heading[i] + math.pi) % (2 * math.pi) - math.pi
            if j == 0:
                bearing_out[i], distance_out[i] = bearing, distance
            facing = -(vx * normals[i, j, 0] + vy * normals[i, j, 1]) / max(distance, 1e-9)
            ok = abs(bearing) < field and distance < reach and facing > math.cos(slant) and not gone[i, j]
            ok = ok and chance[i, j] > miss
            if ok and hidden(start, items, rows[i], centres, radii, i, ex, ey, vx, vy, distance, grid_edge, grid_cell,
                             size):
                ok = False
            if ok and distance < best:
                nearest, best = j, distance
                bearing_out[i], distance_out[i] = bearing, distance
        if best < np.inf:
            seen[i], which[i] = True, nearest
    return seen, bearing_out, distance_out, which


@njit(**PARALLEL)
def look(pos, heading, half, centres, radii, alive, floor, last, now, field, rays, reach, cell, edge, window, shares,
         time, start, items, rows, grid_edge, grid_cell, size):
    """forage2d.Sight.look: marks in last (n x cells²) the floor cells the camera's rays pass over until they hit
    something, and adds to shares the share of floor (n x cells²) seen within window s."""
    n = len(pos)
    cells = int(round(math.sqrt(last.shape[1])))
    for i in prange(n):
        if not alive[i]:
            continue
        for q in range(rays):
            a = heading[i] - field + q * (2 * field / (rays - 1))
            d = (math.cos(a), math.sin(a))
            ox, oy = pos[i, 0], pos[i, 1]
            hit = reach
            for axis in range(2):
                t = (np.sign(d[axis]) * half[i] - (ox, oy)[axis]) / d[axis]
                if t > 0:
                    hit = min(hit, t)
            hit = nearest_post(start, items, rows[i], centres, radii, i, ox, oy, d[0], d[1], hit, reach, grid_edge,
                               grid_cell, size)
            s = 0.0
            while s < hit:
                ci = int((ox + s * d[0] + edge) / cell)
                cj = int((oy + s * d[1] + edge) / cell)
                if 0 <= ci < cells and 0 <= cj < cells:
                    last[i, ci * cells + cj] = now
                s += cell / 2
        count, total = 0, 0
        for c in range(last.shape[1]):
            if floor[i, c]:
                total += 1
                if now - last[i, c] < window:
                    count += 1
        shares[i] += count / max(total, 1)
        time[i] += 1
