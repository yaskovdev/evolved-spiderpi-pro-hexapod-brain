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


@njit(**PARALLEL)
def move(command, velocity, heading, pos, gains, drift, lag, skew, half, centres, radii, margin, impact):
    """world2d.Discs.move in place on velocity, heading, pos and impact (lag: n, skew: n x 2); returns which discs
    touched something."""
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
        for k in range(m):
            r = radii[i, k]
            dx, dy = x - centres[i, k, 0], y - centres[i, k, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < RADIUS + r and r > 0:
                d = max(dist, 1e-9)
                impact[i] = max(0.0, -(vx * dx + vy * dy) / d)
                x = centres[i, k, 0] + dx / d * (RADIUS + r)
                y = centres[i, k, 1] + dy / d * (RADIUS + r)
                touched[i] = True
                break
        limit = half[i] - RADIUS
        cx, cy = min(max(x, -limit), limit), min(max(y, -limit), limit)
        if cx != x or cy != y:
            touched[i] = True
            into = max(vx if x > limit else -vx if x < -limit else 0.0, vy if y > limit else -vy if y < -limit else 0.0)
            impact[i] = max(impact[i], into, 0.0)
        pos[i, 0], pos[i, 1] = cx, cy
        if margin > 0:
            gap = np.inf
            for k in range(m):
                if radii[i, k] > 0:
                    dx, dy = cx - centres[i, k, 0], cy - centres[i, k, 1]
                    gap = min(gap, math.sqrt(dx * dx + dy * dy) - radii[i, k])
            if gap < RADIUS + margin or max(abs(cx), abs(cy)) > half[i] - RADIUS - margin:
                touched[i] = True
    return touched


@njit(**PARALLEL)
def sonar(pos, heading, half, centres, radii, spread):
    """world2d.sonar's nearest hit of the rays (before noise and lost echoes)."""
    n, m = len(pos), centres.shape[1]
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
            for k in range(m):
                px, py = ox - centres[i, k, 0], oy - centres[i, k, 1]
                b = d[0] * px + d[1] * py
                r = radii[i, k]
                disc = b * b - ((px * px + py * py) - r * r)
                t = -b - math.sqrt(max(disc, 0.0))
                if disc > 0 and t > 0 and r > 0:
                    best[i] = min(best[i], t)
    return best


@njit(**PARALLEL)
def camera(pos, heading, centres, radii, tags, normals, gone, chance, camera_x, field, reach, slant, miss):
    """forage2d.camera with chance (n x tags) the uniform numbers it draws for missed sightings."""
    n, f, m = len(pos), tags.shape[1], centres.shape[1]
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
            if ok:
                for k in range(m):
                    if radii[i, k] > 0:
                        t = ((centres[i, k, 0] - ex) * vx + (centres[i, k, 1] - ey) * vy) / max(distance ** 2, 1e-9)
                        t = min(max(t, 0.0), 1.0)
                        dx = ex + t * vx - centres[i, k, 0]
                        dy = ey + t * vy - centres[i, k, 1]
                        if math.sqrt(dx * dx + dy * dy) < radii[i, k]:
                            ok = False
                            break
            if ok and distance < best:
                nearest, best = j, distance
                bearing_out[i], distance_out[i] = bearing, distance
        if best < np.inf:
            seen[i], which[i] = True, nearest
    return seen, bearing_out, distance_out, which


@njit(**PARALLEL)
def look(pos, heading, half, centres, radii, alive, floor, last, now, field, rays, reach, cell, edge, window, shares,
         time):
    """forage2d.Sight.look: marks in last (n x cells²) the floor cells the camera's rays pass over until they hit
    something, and adds to shares the share of floor (n x cells²) seen within window s."""
    n, m = len(pos), centres.shape[1]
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
            for k in range(m):
                r = radii[i, k]
                if r > 0:
                    px, py = ox - centres[i, k, 0], oy - centres[i, k, 1]
                    b = d[0] * px + d[1] * py
                    disc = b * b - ((px * px + py * py) - r * r)
                    t = -b - math.sqrt(max(disc, 0.0))
                    if disc > 0 and t > 0:
                        hit = min(hit, t)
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
