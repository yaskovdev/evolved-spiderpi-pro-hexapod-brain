"""Exp305. Choose a short path to a confirmed disc from a single moving sounder."""
import math

import numpy as np
from numba import njit

from spider import belief_step, step_guard, world2d

LOOKS = np.radians([0, 14, 28, 42, 28, 14, 0, -14, -28, -42, -28, -14, 0])
CENTRAL = math.radians(7)
BEARINGS = np.radians([-16, -8, 0, 8, 16])
OFFSETS = (0., .12, -.12, .24, -.24, .36, -.36, .48, -.48)
ARMS = ("face", "centre", "sweep")


@njit(cache=True)
def arcs(samples, x, y, axis):
    """Possible echo sites in axes along the goal, with the sensor offset along each old heading."""
    points = np.empty((len(samples) * len(BEARINGS), 3))
    c, s = math.cos(axis), math.sin(axis)
    n = 0
    for px, py, heading, echo in samples:
        if not 0. < echo < world2d.SONAR_MAX:
            continue
        h = heading - axis
        u = c * (px - x) + s * (py - y) + world2d.SONAR_X * math.cos(h)
        v = c * (py - y) - s * (px - x) + world2d.SONAR_X * math.sin(h)
        for a in BEARINGS:
            points[n, 0] = u + echo * math.cos(h + a)
            points[n, 1] = v + echo * math.sin(h + a)
            points[n, 2] = step_guard.RADIUS
            n += 1
    return points[:n]


@njit(cache=True)
def best_route(distance, points):
    """Minimise length plus worst intrusion, not a sum of correlated readings."""
    best, offset = math.inf, 0.
    for b in OFFSETS:
        length = 2 * math.hypot(.25 * distance, b) + .5 * distance
        if length >= best:
            continue
        closest = .36
        x = y = 0.
        for u, v in ((.25 * distance, b), (.75 * distance, b), (distance, 0.)):
            dx, dy = u - x, v - y
            for p in points:
                rx, ry = p[0] - x, p[1] - y
                t = (rx * dx + ry * dy) / max(1e-12, dx * dx + dy * dy)
                t = max(0., min(1., t))
                closest = min(closest, math.hypot(rx - t * dx, ry - t * dy))
            x, y = u, v
        cost = length + 6 * (.36 - closest)
        if cost < best:
            best, offset = cost, b
    return offset, best


@njit(cache=True)
def route(distance, points):
    return best_route(distance, points)[0]


def turn(angle):
    return max(-1., min(1., angle / (step_guard.TURN * world2d.DECIDE)))


def follow(target, axis, distance, offset, leg, speeds, *, second_fraction=1., first_remaining=.75):
    """The bends move with the filtered mark. The gyro keeps the axes chosen at departure."""
    c, s = math.cos(axis), math.sin(axis)
    x, y = target
    while leg < 2:
        dx = -(first_remaining if leg == 0 else .25) * distance
        dy = offset if leg == 0 else second_fraction * offset
        x = target[0] + c * dx - s * dy
        y = target[1] + s * dx + c * dy
        if math.hypot(x, y) > .05:
            break
        leg += 1
        x, y = target
    t = turn(math.atan2(target[1], target[0])) if math.hypot(*target) > .35 else 0.
    f, side = x / (speeds[0] if x >= 0 else speeds[1]), y / speeds[2]
    scale = max(1., 2 * abs(f), 2 * abs(side))
    return (t, f / scale, side / scale), leg


def brake(command, previous, echo):
    if not 0. < echo < world2d.SONAR_MAX:
        return
    sites = arcs(np.array([[0., 0., 0., echo]]), 0., 0., 0.)
    for _ in range(2):
        if step_guard.clearance(sites, previous, *command) > -np.inf:
            return
        command[1:] *= .5
    command[1:] = 0.


class Policy:
    def __init__(self, n, arm, speeds, *, looks=LOOKS):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.speeds = speeds
        self.looks = looks
        self.first = np.full(n, np.inf)
        self.start = np.full(n, -1, int)
        self.samples = np.full((n, len(looks), 4), np.nan)
        self.distance = np.zeros(n)
        self.axis = np.zeros(n)
        self.offset = np.full(n, np.nan)
        self.first_remaining = .75
        self.second_fraction = 1.
        self.leg = np.zeros(n, int)
        self.records = []

    def route_points(self, i, x, y):
        return arcs(self.samples[i], x, y, self.axis[i])

    def choose(self, i, points):
        return route(self.distance[i], points)

    def destination(self, i, target, heading):
        return target

    def decide(self, o, teacher, previous, proposed):
        out = proposed[:, :3].copy()
        out[:, 1:] *= .5
        reason = np.where(np.any(out[:, 1:] != 0., axis=1), belief_step.SLOWER, belief_step.UNCHANGED)
        target, pending = belief_step.relative_marks(teacher.memory)
        t = len(self.records)
        scan = np.zeros(len(out), bool)
        used = np.zeros(len(out), bool)
        bearings = np.full(len(out), np.nan)
        for i in np.flatnonzero(o["alive"] & (proposed[:, 3] <= 0.)):
            if not np.isfinite(target[i, 0]):
                if np.isfinite(pending[i, 0]):
                    self.first[i] = min(t, self.first[i])
                if t < 3 or self.first[i] <= t < self.first[i] + 6:
                    out[i] = 0.
                    if np.isfinite(pending[i, 0]):
                        out[i, 0] = turn(math.atan2(pending[i, 1], pending[i, 0]))
                    reason[i] = belief_step.CHECK_MAT
                continue

            if self.start[i] < 0:
                self.start[i] = t
            k = t - self.start[i]
            angle = math.atan2(target[i, 1], target[i, 0])
            heading = o["heading"][i]
            x, y = o["pos"][i]
            echo = o["reading"][i] if o["sonar_fresh"][i] else np.nan
            # A reading precedes the command. The first look is observed one decision later.
            if 0 < k <= len(self.looks):
                bearings[i] = -angle
                if (self.arm != "centre" or abs(angle) <= CENTRAL) and 0. < echo < world2d.SONAR_MAX:
                    self.samples[i, k - 1] = x, y, heading, echo
                    used[i] = True
            if k < len(self.looks):
                scan[i] = True
                aim = angle if self.arm == "face" else angle + self.looks[k]
                out[i] = turn(aim), 0., 0.
                reason[i] = belief_step.CHECK_PATH
                continue

            if np.isnan(self.offset[i]):
                self.axis[i] = heading + angle
                self.distance[i] = math.hypot(*target[i])
                points = self.route_points(i, x, y)
                self.offset[i] = self.choose(i, points)
                if self.offset[i] == 0.:
                    self.leg[i] = 2
            goal = self.destination(i, target[i], heading)
            out[i], self.leg[i] = follow(goal, self.axis[i] - heading, self.distance[i], self.offset[i],
                                         self.leg[i], self.speeds, second_fraction=self.second_fraction,
                                         first_remaining=self.first_remaining)
            brake(out[i], previous[i], echo)
            reason[i] = belief_step.AVOID
        self.records.append(dict(scan=scan, used=used, bearing=bearings, bend=self.offset.copy(), leg=self.leg.copy()))
        return out, reason

    def save(self, log):
        for k in self.records[0]:
            log[k] = np.stack([r[k] for r in self.records])
