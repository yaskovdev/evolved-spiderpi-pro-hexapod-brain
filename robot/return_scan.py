"""Exp308. Timed sonar samples on the approach to a confirmed mark."""
import json
from functools import lru_cache

import numpy as np

from robot import echo_clock
from spider import sonar_route, world2d

LOOKS = np.radians([0., 28., 0., -28., 0.])
RATE = echo_clock.HZ // echo_clock.EVERY
BLOCK = RATE * len(LOOKS)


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
    usable = blocks[rng.integers(len(blocks), size=(count + BLOCK - 1) // BLOCK)].ravel()[:count]
    return usable, rng.normal(0., world2d.SONAR_NOISE, count)


class Scan(sonar_route.Policy):
    def __init__(self, arm, speeds):
        super().__init__(1, "sweep" if arm == "decline" else arm, speeds, looks=LOOKS)
        self.buffer = []
        self.used = 0
        self.gap = self.intrusion = None

    def route_points(self, i, x, y):
        if len(self.buffer) != BLOCK:
            raise ValueError(f"expected {BLOCK} scheduled samples, got {len(self.buffer)}")
        samples = np.array(self.buffer)
        bearing = (samples[:, 2] - self.axis[i] + np.pi) % (2 * np.pi) - np.pi
        usable = (samples[:, 3] > 0.) & (samples[:, 3] < world2d.SONAR_MAX)
        if self.arm == "centre":
            usable &= np.abs(bearing) <= sonar_route.CENTRAL
        self.used = int(usable.sum())
        self.gap = echo_clock.gap(np.degrees(bearing[usable]), half=28.)
        points = sonar_route.arcs(samples[usable], x, y, self.axis[i])
        self.intrusion = min(echo_clock.intrusion(points[:, :2], b, self.distance[i]) for b in sonar_route.OFFSETS)
        return points

    def veto(self):
        return self.gap is not None and (self.gap > 16. or self.intrusion > .02)
