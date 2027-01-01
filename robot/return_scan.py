"""Exp308. Timed sonar samples on the approach to a confirmed mark."""
import json
import math
from functools import lru_cache

import numpy as np

from robot import echo_clock
from spider import sonar_route, world2d

LOOKS = np.radians([0., 28., 0., -28., 0.])
RATE = echo_clock.HZ // echo_clock.EVERY
BLOCK = RATE * len(LOOKS)
RIM = .12
GOALS = tuple((-RIM * math.cos(k * math.pi / 4), RIM * math.sin(k * math.pi / 4)) for k in range(8))
WIDTHS = dict(direct=0., quarter=.25, half=.5, threequarters=.75)


@lru_cache(maxsize=1)
def windows():
    blocks = []
    for path in echo_clock.TURNS:
        with np.load(path) as data:
            log = json.loads(str(data["meta"]))["log"]
        table, _, _ = echo_clock.samples(log)
        if len(table["usable"]) >= BLOCK:
            blocks.append(np.lib.stride_tricks.sliding_window_view(table["usable"], BLOCK))
    return np.concatenate(blocks)


def clock(seed, seconds):
    """Reuse contiguous loss patterns, never the old ranges or the recorded angles."""
    rng = np.random.default_rng([seed, 308])
    count = seconds * RATE + 1
    blocks = windows()
    # Draw exp308's entire prefix first. Drawing more masks up front changes even the first range.
    prefix = min(count, 24 * RATE + 1)
    usable = blocks[rng.integers(len(blocks), size=(prefix + BLOCK - 1) // BLOCK)].ravel()
    noise = rng.normal(0., world2d.SONAR_NOISE, prefix)
    # Preserve exp310's 40 s prefix too, including the unused end of its last loss block.
    for end in (min(count, 40 * RATE + 1), count):
        if end <= len(noise):
            continue
        more = (end - len(usable) + BLOCK - 1) // BLOCK
        usable = np.r_[usable, blocks[rng.integers(len(blocks), size=more)].ravel()]
        noise = np.r_[noise, rng.normal(0., world2d.SONAR_NOISE, end - len(noise))]
    return usable[:count], noise


def endpoint(distance, points, count):
    """Exp310. Points and candidate displacements are in axes towards the filtered centre at departure."""
    bend, best = sonar_route.best_route(distance, points)
    choice = 0, bend, distance, 0.
    for index, (x, y) in enumerate(GOALS[:count], 1):
        d = math.hypot(distance + x, y)
        angle = math.atan2(y, distance + x)
        c, s = math.cos(angle), math.sin(angle)
        rotated = points.copy()
        rotated[:, :2] = points[:, :2] @ np.array([[c, -s], [s, c]])
        bend, cost = sonar_route.best_route(d, rotated)
        if cost + RIM < best - 1e-12:
            best = cost + RIM
            choice = index, bend, d, angle
    return choice


class Scan(sonar_route.Policy):
    def __init__(self, arm, speeds):
        self.count = {"short": 1, "region": len(GOALS)}.get(arm, 0)
        super().__init__(1, "sweep" if arm == "decline" or self.count else arm, speeds, looks=LOOKS)
        self.goal = 0
        self.shift = np.zeros(2)
        self.buffer = []
        self.used = 0
        self.gap = self.intrusion = None

    def route_points(self, i, x, y, *, echoes=None):
        if len(self.buffer) != BLOCK:
            raise ValueError(f"expected {BLOCK} scheduled samples, got {len(self.buffer)}")
        samples = np.asarray(self.buffer if echoes is None else echoes)
        if samples.shape != (BLOCK, 4):
            raise ValueError("incomplete sweep")
        bearing = (samples[:, 2] - self.axis[i] + np.pi) % (2 * np.pi) - np.pi
        usable = (samples[:, 3] > 0.) & (samples[:, 3] < world2d.SONAR_MAX)
        if self.arm == "centre":
            usable &= np.abs(bearing) <= sonar_route.CENTRAL
        self.used = int(usable.sum())
        self.gap = echo_clock.gap(np.degrees(bearing[usable]), half=28.)
        points = sonar_route.arcs(samples[usable], x, y, self.axis[i])
        self.intrusion = min(echo_clock.intrusion(points[:, :2], b, self.distance[i]) for b in sonar_route.OFFSETS)
        return points

    def choose(self, i, points):
        if not self.count or self.intrusion <= .02:
            return super().choose(i, points)
        self.goal, bend, self.distance[i], angle = endpoint(self.distance[i], points, self.count)
        if self.goal:
            c, s = math.cos(self.axis[i]), math.sin(self.axis[i])
            x, y = GOALS[self.goal - 1]
            self.shift[:] = c * x - s * y, s * x + c * y
            self.axis[i] += angle
        return bend

    def destination(self, i, target, heading):
        if not self.goal:
            return target
        # Only steering sees this offset. The rest decision uses the unmodified mat posterior.
        x, y = self.shift
        c, s = math.cos(heading), math.sin(heading)
        return target + [c * x + s * y, c * y - s * x]

    def veto(self):
        return self.gap is not None and (self.gap > 16. or self.intrusion > .02)


class Bend(Scan):
    """Exp319. Only change the lateral displacement after Region has fixed the goal and axes."""
    def __init__(self, arm, speeds):
        super().__init__("region", speeds)
        self.fraction = WIDTHS[arm]

    def choose(self, i, points):
        return self.fraction * super().choose(i, points)
