"""
The reflex with memory (planner2d.Reflex) compiled with numba, for the CPU: the same memory, frontier, forgetting and
network, robot by robot in one loop (in parallel threads) instead of a few hundred small torch calls a decision, which
were most of a generation's time. It computes in float64 where the torch code is float32, so tracks agree until a
rounding difference first tips a decision: on 256 seeds of the changing world 88 % of memory1's episodes (70 % of a
frontier brain's) score exactly the same, and the mean fitness differs by 0.5 ± 0.7 (1.1 ± 0.9), within the noise.
planner2d.make_reflex picks it on the CPU when numba is installed.
"""
import math

import numpy as np
from numba import njit, prange

from spider import forage2d, planner2d
from spider.planner2d import (APPROACH, BLOCK, BLOCKED, CELL, EXTENT, FREE, GRID, GROWTH_LIMIT, LIMIT, MEMBERS,
                              NOTICE, OCCUPIED, PRIOR, RADIUS, REFLEX_HIDDEN, SONAR_MAX, SONAR_X, TAG_LIMIT, UNLOOKED)

CAMERA_X, FIELD, REACH = forage2d.CAMERA_X, forage2d.FIELD, forage2d.REACH
AMBIENT, HOT = forage2d.AMBIENT, forage2d.HOT
SONAR_STEPS = len(np.arange(0.0, SONAR_MAX, CELL / 2))
CAMERA_STEPS = len(np.arange(0.0, REACH, CELL / 2))
BLOCKS = GRID // BLOCK
TOUCHED = 3 + SONAR_STEPS + 1 + 5


@njit(cache=True, inline="always")
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True, inline="always")
def cell(x, y):
    i = math.floor((x + EXTENT) / CELL)
    j = math.floor((y + EXTENT) / CELL)
    inside = 0 <= i < GRID and 0 <= j < GRID
    return min(max(i, 0), GRID - 1) * GRID + min(max(j, 0), GRID - 1), inside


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


@njit(cache=True, parallel=True)
def step(now, pos, heading, temperature, overheated, reading, battery_now, seen, bearing, distance, which, normal,
         alive, grid, looked, counts, food, known, until, misses, regrow, growth, gain_sums, previous, h, last_pos,
         last_heading, expected, battery, flags, w_in, w_out, frontier, w1, b1, w2, b2, w3, b3, x_mean, x_std, y_mean,
         y_std, command):
    """One decision of every robot: remembers what it senses, then gives its command (into command)."""
    n = len(pos)
    has_expected, has_battery = flags[0] == 1, flags[1] == 1
    blocks = (np.arange(BLOCKS) + 0.5) * BLOCK * CELL - EXTENT
    for r in prange(n):
        px, py, hd = pos[r, 0], pos[r, 1], heading[r]
        cos_h, sin_h = math.cos(hd), math.sin(hd)
        touched = np.empty(TOUCHED, np.int64)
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
                        grid[r, k] += OCCUPIED
                        touched[t_count] = k
                        t_count += 1
        # The sonar: free along the ray up to the echo, occupied at it; without an echo nothing.
        ox, oy = px + SONAR_X * cos_h, py + SONAR_X * sin_h
        if reading[r] < SONAR_MAX - 0.1:
            for q in range(SONAR_STEPS):
                d = q * (CELL / 2)
                if d < reading[r] - CELL:
                    k, inside = cell(ox + d * cos_h, oy + d * sin_h)
                    if inside:
                        grid[r, k] += FREE
                        touched[t_count] = k
                        t_count += 1
            k, inside = cell(ox + reading[r] * cos_h, oy + reading[r] * sin_h)
            if inside:
                grid[r, k] += OCCUPIED
                touched[t_count] = k
                t_count += 1
        # Where it stands is free.
        for ax, ay in ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            k, inside = cell(px + ax * (RADIUS - CELL), py + ay * (RADIUS - CELL))
            if inside:
                grid[r, k] += 2 * FREE
                touched[t_count] = k
                t_count += 1
        for q in range(t_count):
            k = touched[q]
            grid[r, k] = min(max(grid[r, k], -LIMIT), LIMIT)
        # The food: a tag seen is remembered with its pose; one eaten or found missing is gone for a while.
        if which[r] >= 0:
            ex, ey = px + CAMERA_X * cos_h, py + CAMERA_X * sin_h
            angle = hd + bearing[r]
            k = min(which[r], TAG_LIMIT - 1)
            food[r, k, 0] = ex + distance[r] * math.cos(angle) + APPROACH * normal[r, 0]
            food[r, k, 1] = ey + distance[r] * math.sin(angle) + APPROACH * normal[r, 1]
            food[r, k, 2] = math.atan2(-normal[r, 1], -normal[r, 0])
            known[r, k] = True
            until[r, k] = 0.0
            misses[r, k] = 0.0
        nearest, best = 0, np.inf
        for k in range(TAG_LIMIT):
            d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2) if known[r, k] else 1e3
            if d < best:
                nearest, best = k, d
        ate = has_battery and battery_now[r] > battery[r] + 0.01
        there = best < 0.25 and abs(wrap(hd - food[r, nearest, 2])) < 0.3 and which[r] < 0
        if there and until[r, nearest] <= now:
            misses[r, nearest] += 1
        if ate:
            misses[r, nearest] = 0.0
        if ate or there:
            until[r, nearest] = now + regrow[r] * math.exp(min(growth[r] * misses[r, nearest], GROWTH_LIMIT))
        battery[r] = battery_now[r]
        # The senses.
        nearest, best = 0, np.inf
        for k in range(TAG_LIMIT):
            if known[r, k] and until[r, k] <= now:
                d = math.sqrt((px - food[r, k, 0]) ** 2 + (py - food[r, k, 1]) ** 2)
                if d < best:
                    nearest, best = k, d
        any_food = 1.0 if best < np.inf else 0.0
        towards = wrap(math.atan2(food[r, nearest, 1] - py, food[r, nearest, 0] - px) - hd)
        face = wrap(food[r, nearest, 2] - hd)
        inputs = w_in.shape[2] - REFLEX_HIDDEN
        x = np.zeros(inputs + REFLEX_HIDDEN)
        x[0], x[1], x[2] = 1.0, reading[r] / SONAR_MAX, battery[r]
        x[3], x[4], x[5] = heat_level(temperature[r]), overheated[r], seen[r]
        x[6], x[7] = seen[r] * bearing[r] / FIELD, seen[r] * distance[r] / REACH
        x[8] = any_food
        x[9] = any_food * min(best, 4.0) / 4 if any_food > 0 else 0.0
        x[10], x[11], x[12] = any_food * math.sin(towards), any_food * math.cos(towards), any_food * face / math.pi
        for q in range(4):
            danger = 0.0
            for spread in (0.0, -0.4, 0.4):
                a = hd + spread + q * 0.5 * math.pi
                k, inside = cell(px + (RADIUS + 0.1) * math.cos(a), py + (RADIUS + 0.1) * math.sin(a))
                danger = max(danger, max(grid[r, k], 0.0) / LIMIT if inside else 1.0)
            x[13 + q] = danger
        if frontier:
            ex, ey = px + CAMERA_X * cos_h, py + CAMERA_X * sin_h
            for ray in range(7):
                a = hd - FIELD + ray * (2 * FIELD / 6)
                for q in range(CAMERA_STEPS):
                    d = q * (CELL / 2)
                    k, inside = cell(ex + d * math.cos(a), ey + d * math.sin(a))
                    if inside and looked[r, k] == 0:
                        looked[r, k] = 1.0
                        counts[r, (k // GRID) // BLOCK * BLOCKS + (k % GRID) // BLOCK] += 1
            near, far = 0, np.inf
            for b in range(BLOCKS * BLOCKS):
                if counts[r, b] < UNLOOKED * BLOCK * BLOCK:
                    d = math.sqrt((blocks[b // BLOCKS] - px) ** 2 + (blocks[b % BLOCKS] - py) ** 2)
                    if d < far:
                        near, far = b, d
            if far < np.inf:
                way = wrap(math.atan2(blocks[near % BLOCKS] - py, blocks[near // BLOCKS] - px) - hd)
                x[17], x[18], x[19], x[20] = 1.0, min(far, 4.0) / 4, math.sin(way), math.cos(way)
        for q in range(REFLEX_HIDDEN):
            x[inputs + q] = h[r, q]
        for q in range(REFLEX_HIDDEN):
            s = 0.0
            for i in range(len(x)):
                s += w_in[r, q, i] * x[i]
            h[r, q] = math.tanh(s)
        stopped = 1.0 - overheated[r]
        for a in range(3):
            s = w_out[r, a, 0]
            for q in range(REFLEX_HIDDEN):
                s += w_out[r, a, q + 1] * h[r, q]
            command[r, a] = math.tanh(s) * stopped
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


class FastReflex:
    """planner2d.Reflex's interface (an agent for forage2d.run) on the compiled step."""

    def __init__(self, model, params, copies, life):
        params = np.asarray(params, float)
        self.copies, self.life = copies, life
        n = len(params)
        self.forgetting = params.shape[1] in (planner2d.REFLEX_PARAMETERS + planner2d.FORGET_PARAMETERS,
                                              planner2d.FRONTIER_PARAMETERS + planner2d.FORGET_PARAMETERS)
        self.regrow = np.full(n, 60 * math.log1p(math.exp(0.0)))
        self.growth = np.zeros(n)
        if self.forgetting:
            self.regrow = 60 * np.logaddexp(0.0, params[:, -2])
            self.growth = params[:, -1].copy()
            params = params[:, :-planner2d.FORGET_PARAMETERS]
        self.frontier = params.shape[1] == planner2d.FRONTIER_PARAMETERS
        inputs = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS * self.frontier
        k = REFLEX_HIDDEN * (inputs + REFLEX_HIDDEN)
        self.w_in = np.ascontiguousarray(params[:, :k].reshape(n, REFLEX_HIDDEN, inputs + REFLEX_HIDDEN))
        self.w_out = np.ascontiguousarray(params[:, k:].reshape(n, 3, REFLEX_HIDDEN + 1))
        self.model = tuple(np.ascontiguousarray(getattr(model, key).cpu().numpy(), float) for key in
                           ("w1", "b1", "w2", "b2", "w3", "b3", "x_mean", "x_std", "y_mean", "y_std"))
        self.grid, self.looked = np.zeros((n, GRID * GRID)), np.zeros((n, GRID * GRID))
        self.counts = np.zeros((n, BLOCKS * BLOCKS))
        self.food, self.known = np.zeros((n, TAG_LIMIT, 3)), np.zeros((n, TAG_LIMIT), bool)
        self.until, self.misses = np.zeros((n, TAG_LIMIT)), np.zeros((n, TAG_LIMIT))
        self.gain_sums = np.full((n, 2, 3), PRIOR)
        self.previous, self.h = np.zeros((n, 3)), np.zeros((n, REFLEX_HIDDEN))
        self.last_pos, self.last_heading, self.expected = np.zeros((n, 2)), np.zeros(n), np.zeros((n, 3))
        self.battery, self.flags = np.zeros(n), np.zeros(2, np.int64)
        self.command = np.zeros((n, 3))

    def __call__(self, o):
        f = lambda key, kind=float: np.ascontiguousarray(o[key], kind)
        step(float(o["time"]), f("pos"), f("heading"), f("temperature"), f("overheated"), f("reading"),
             f("battery"), f("seen"), f("bearing"), f("distance"), f("which", np.int64), f("normal"),
             f("alive", bool), self.grid, self.looked, self.counts, self.food, self.known, self.until, self.misses,
             self.regrow, self.growth, self.gain_sums, self.previous, self.h, self.last_pos, self.last_heading,
             self.expected, self.battery, self.flags, self.w_in, self.w_out, self.frontier, *self.model, self.command)
        self.flags[:] = 1
        return self.command.copy()
