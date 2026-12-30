"""Exp303: a short, uncertain map for choosing the next command, independent of the route map."""
import math

import numpy as np
from numba import njit

from spider import forage2d, mat_slam, step_guard, world2d

KEEP = 6
SECTOR = 2 * forage2d.FIELD / (forage2d.WALL_RAYS - 1)
# Sites just outside the legs, out to a step and its stopping reserve.
ANGLES = np.arange(48) * (math.tau / 48)
SITES = np.array([(r * math.cos(a), r * math.sin(a)) for a in ANGLES for r in np.arange(.30, .66, .04)])
RANGE_FACTORS = (.75, 1., 1.25)
UNCHANGED, SLOWER, AVOID, CHECK_MAT, CHECK_PATH = range(5)


@njit(cache=True)
def posterior(echo, camera):
    """One local obstacle versus free. Log likelihood ratios are design assumptions, not calibrated odds."""
    return 1. / (1. + 9. * math.exp(-echo - camera))


@njit(cache=True)
def evidence(x, y, history, near, target):
    """Keep a shared range error across all frames, or clutter. An absent hit is not a free ray."""
    sound = clear = 0.
    hit = np.zeros(3)
    floor = np.zeros(3)
    for h in history:
        age = h[0]
        if age < 0. or age > KEEP:
            continue
        weight = 1. - age / (KEEP + 1.)
        dx, dy = x - h[1], y - h[2]
        u, v = h[3] * dx + h[4] * dy, -h[4] * dx + h[3] * dy
        a = u - world2d.SONAR_X
        if 0. < h[5] < world2d.SONAR_MAX and a > 0.:
            r = math.hypot(a, v)
            if abs(v) <= .025 + .20 * a and abs(r - h[5]) <= .055 + .012 * age:
                sound = max(sound, 5. * weight)
            if abs(v) < .105 * a and r < h[5] - .07:
                clear = max(clear, 1.6 * weight)
        a = u - forage2d.CAMERA_X
        if a <= 0. or abs(v) > a * math.tan(forage2d.FIELD):
            continue
        k = int((math.atan2(v, a) + forage2d.FIELD) / SECTOR + .5)
        d = h[6 + k]
        if not 0. < d < forage2d.WALL_REACH:
            continue
        r = math.hypot(a, v)
        width = .04 + .012 * age + .04 * d
        for j, factor in enumerate(RANGE_FACTORS):
            if d <= near[k] + .0005:
                if r <= d * factor + width:
                    hit[j] = max(hit[j], 1.8 * weight)
            elif abs(r - d * factor) <= width:
                hit[j] = max(hit[j], 3.2 * weight)
            elif near[k] < r < d * factor - width:
                floor[j] = max(floor[j], 1.2 * weight)
    # Do not multiply repeated images as independent witnesses. A positive echo survives a missed beam.
    echo = sound if sound > 0. else -clear
    clutter = posterior(echo, 0.)
    alternative = np.empty(3)
    for j in range(3):
        alternative[j] = posterior(echo, hit[j] if hit[j] > 0. else -floor[j])
    # Near a confirmed target the mat itself can end a floor ray. Never discard the obstacle alternative.
    mat = math.hypot(target[0] - x, target[1] - y) < .22
    ghost = .65 if mat else .20
    risk = ghost * clutter + (1. - ghost) * (.25 * alternative[0] + .5 * alternative[1] + .25 * alternative[2])
    spread = max(clutter, alternative.max()) - min(clutter, alternative.min())
    return risk, spread


def nearby(history, now, pos, heading):
    """Old sensor origins and axes in the present body frame, using only onboard odometry."""
    old = history.copy()
    old[:, :, 0] = now - history[:, :, 0]
    delta = history[:, :, 1:3] - pos[:, None, :]
    c, s = np.cos(heading)[:, None], np.sin(heading)[:, None]
    old[:, :, 1] = c * delta[:, :, 0] + s * delta[:, :, 1]
    old[:, :, 2] = -s * delta[:, :, 0] + c * delta[:, :, 1]
    yaw = history[:, :, 3] - heading[:, None]
    old[:, :, 3], old[:, :, 4] = np.cos(yaw), np.sin(yaw)
    return old


@njit(cache=True)
def sweep(previous, turn, forward, side):
    """Upper travel estimate: finish the old command, then the next one through braking."""
    # First-order lag: from rest, a second at constant demand followed by a full stop integrates
    # to one second at speed. In addition reserve the previous velocity's remaining integral.
    path = np.zeros((5, 2))
    x = y = yaw = 0.
    for j in range(5):
        t, f, s = (previous[0], previous[1], previous[2]) if j == 0 else (turn, forward, side)
        dt = .20 if j == 0 else world2d.DECIDE / 4
        angle = dt * (t * step_guard.TURN + abs(t) * world2d.REAL_TURN_SKEW + max(f, 0.) * world2d.REAL_CURVE)
        c, si = math.cos(yaw + angle / 2), math.sin(yaw + angle / 2)
        yaw += angle
        vx, vy = (step_guard.FORWARD if f >= 0 else step_guard.BACK) * f, step_guard.SIDE * s
        # Parquet calibration, plus 30% for an unexpectedly fast step.
        x += dt * 1.25 * 1.30 * (c * vx - si * vy)
        y += dt * 1.25 * 1.30 * (si * vx + c * vy)
        path[j, 0], path[j, 1] = x, y
    return path


@njit(cache=True)
def exposure(path, sites, risk, spread):
    """Worst new intrusion into a possible obstacle, and which ambiguous site to check by sonar."""
    worst = value = angle = 0.
    radius = step_guard.RADIUS
    for k in range(len(sites)):
        x, y = sites[k]
        # The motion before a stop now is shared by all alternatives.
        baseline = min(radius**2, (x - path[0, 0])**2 + (y - path[0, 1])**2)
        closest = baseline
        for j in range(1, len(path)):
            u, v = x - path[j, 0], y - path[j, 1]
            closest = min(closest, u * u + v * v)
        if closest >= baseline:
            continue
        depth = min(1., (math.sqrt(baseline) - math.sqrt(closest)) / .07)
        worst = max(worst, depth * risk[k])
        if x > 0. and abs(y) < x and spread[k] * depth > value:
            value = spread[k] * depth
            angle = math.atan2(y, x)
    return worst, value, angle


@njit(cache=True)
def choose(history, previous, proposed, target, sites, near):
    turn, f, s = proposed[0], proposed[1], proposed[2]
    if f == 0. and s == 0.:
        return f, s, 0., 0.
    risk, spread = np.empty(len(sites)), np.empty(len(sites))
    for k in range(len(sites)):
        risk[k], spread[k] = evidence(sites[k, 0], sites[k, 1], history, near, target)
    best, doubt, angle = exposure(sweep(previous, turn, f, s), sites, risk, spread)
    ahead, side = f, s
    # Penalise departing from the teacher in approximate metres. Turning is the teacher's throughout.
    for u, v in ((.5 * f, .5 * s), (.5 * f, -1.), (.5 * f, 1.), (0., -1.), (0., 1.), (0., 0.)):
        loss = .36 * math.hypot(u - f, .47 * (v - s))
        if loss >= best:
            continue
        cost, _, _ = exposure(sweep(previous, turn, u, v), sites, risk, spread)
        if cost + loss < best:
            best, ahead, side = cost + loss, u, v
    return ahead, side, doubt, angle


def confirmed(memory):
    """Nearest confirmed mark in the teacher's corrected body frame."""
    slam = memory.mat_slam
    rows = np.arange(len(memory.pos))
    marks = slam.mean[:, mat_slam.BASE:].reshape(len(rows), -1, 2) - memory.pos[:, None]
    nearest = np.where(slam.known, np.linalg.norm(marks, axis=2), np.inf).argmin(axis=1)
    target = forage2d.turned(marks[rows, nearest], -memory.heading)
    target[~slam.known.any(axis=1)] = np.inf
    return target, nearest


def relative_marks(memory):
    """Nearest confirmed mark and latest tentative mark in the same corrected frame as the teacher."""
    target, _ = confirmed(memory)
    slam = memory.mat_slam
    rows = np.arange(len(target))
    latest = np.where(slam.count > 0, slam.seen_last, -np.inf).argmax(axis=1)
    pending = forage2d.turned(slam.first[rows, latest] - memory.pos, -memory.heading)
    recent = (slam.count[rows, latest] > 0) & (memory.now - slam.seen_last[rows, latest] <= 1.25)
    pending[np.isfinite(target[:, 0]) | ~recent] = np.inf
    return target, pending


class Policy:
    """The same step selector with no extra observations, a pause, or a pause with a body turn."""

    def __init__(self, n, arm):
        if arm not in ("stock", "slow", "passive", "wait", "look"):
            raise ValueError(arm)
        self.arm = arm
        self.history = np.zeros((n, KEEP + 1, 6 + forage2d.WALL_RAYS))
        self.history[:, :, 0] = -np.inf
        self.index = 0
        self.mat_checks = np.zeros(n, int)
        self.path_checks = np.zeros(n, int)
        self.checked = np.full(n, -np.inf)

    def record(self, o):
        h = self.history[:, self.index]
        self.index = (self.index + 1) % self.history.shape[1]
        h[:, 0], h[:, 1:3], h[:, 3] = o["time"], o["pos"], o["heading"]
        h[:, 5] = np.where(o["sonar_fresh"], o["reading"], np.nan)
        fresh = o["frame_fresh"] & (o["frame_age"] >= 0.) & (o["frame_age"] < .5)
        h[:, 6:] = np.where(fresh[:, None], o["walls"], np.nan)
        return nearby(self.history, o["time"], o["pos"], o["heading"])

    def decide(self, o, teacher, previous, proposed):
        out = proposed[:, :3].copy()
        reason = np.zeros(len(out), int)
        if self.arm == "stock":
            return out, reason
        if self.arm == "slow":
            out[:, 1:] *= .5
            reason[np.any(out[:, 1:] != 0., axis=1)] = SLOWER
            return out, reason
        history = self.record(o)
        target, pending = relative_marks(teacher.memory)
        now = o["time"]
        for i in np.flatnonzero(o["alive"] & (proposed[:, 3] <= 0.)):
            f, s, doubt, angle = choose(history[i], previous[i], proposed[i], target[i], SITES, forage2d.WALL_NEAR)
            if f != out[i, 1] or s != out[i, 2]:
                reason[i] = AVOID
                out[i, 1:] = f, s
            if self.arm == "passive":
                continue
            if np.isfinite(pending[i, 0]) and self.mat_checks[i] < 2:
                angle = math.atan2(pending[i, 1], pending[i, 0])
                self.mat_checks[i] += 1
                reason[i] = CHECK_MAT
            elif doubt >= .20 and now - self.checked[i] >= 5. and self.path_checks[i] < 3:
                self.path_checks[i] += 1
                reason[i] = CHECK_PATH
            else:
                continue
            self.checked[i] = now
            out[i] = 0.
            if self.arm == "look":
                out[i, 0] = max(-1., min(1., angle / (step_guard.TURN * world2d.DECIDE)))
        return out, reason
