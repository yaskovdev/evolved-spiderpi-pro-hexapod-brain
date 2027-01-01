"""Exp457. Remember possible views, not empty floor, on a search with no usable report."""
import math
from collections import deque

import numpy as np

from robot import four_post_trial, path_correction, route_menu, target_search
from spider import forage2d, mat_slam, sonar_route, step_guard, world2d

MODES = ("pause", "age", "pair")
TURNS = np.radians([28., 14., 0., -14., -28.])
GAP = math.radians(14.)
EDGES = (forage2d.WALL_ANGLES[:-1] + forage2d.WALL_ANGLES[1:]) / 2


class Coverage:
    def __init__(self, pair, centres=target_search.CENTRES):
        self.pair = pair
        self.centres = centres
        self.last = np.zeros((2, len(centres)), int)
        self.recent = deque(maxlen=int(mat_slam.EXPIRE))
        self.previous = None
        self.time = 0

    def observe(self, pos, yaw, walls):
        self.time += 1
        now = np.array([*pos, yaw])
        if self.previous is None:
            self.points = self.centres @ path_correction.axes(yaw).T + pos
            self.previous = now
        exposure = now - .2 * (now - self.previous)
        self.previous = now
        field, bearing, depth = target_search.view(self.points - exposure[:2], exposure[2])
        ranges = walls[np.searchsorted(EDGES, bearing)]
        visible = np.stack((field, field & (depth <= ranges)))
        if self.pair:
            complete = np.zeros_like(visible)
            for eligible, angle in self.recent:
                complete |= eligible & (np.abs(bearing - angle) >= GAP)
            self.last[visible & complete] = self.time
            self.recent.append((visible, bearing))
        else:
            self.last[visible] = self.time

    def matches(self, field, bearing, ahead):
        # The last eligible view for the second prediction is one decision newer.
        lo, hi = np.full(self.last.shape, np.inf), np.full(self.last.shape, -np.inf)
        for age, (eligible, angle) in enumerate(reversed(self.recent), ahead):
            if age > mat_slam.EXPIRE:
                break
            np.minimum(lo, angle, out=lo, where=eligible)
            np.maximum(hi, angle, out=hi, where=eligible)
        return field[:, None] & ((bearing[:, None] - lo >= GAP) | (hi - bearing[:, None] >= GAP))

    def scores(self, previous):
        origin = self.previous[2] + .08 * previous * step_guard.TURN * world2d.DECIDE
        delta = self.points - self.previous[:2]
        first = origin + .72 * TURNS
        second = (origin + TURNS[:, None] + .72 * TURNS).ravel()
        f, a, _ = target_search.view(delta, first[:, None])
        g, b, _ = target_search.view(delta, second[:, None])
        if self.pair:
            old = np.repeat(self.matches(f, a, 1), len(TURNS), axis=0) | self.matches(g, b, 2)
            both = np.repeat(f, len(TURNS), axis=0) & g & (np.abs(np.repeat(a, len(TURNS), axis=0) - b) >= GAP)
            covered = old | both[:, None]
        else:
            covered = (np.repeat(f, len(TURNS), axis=0) | g)[:, None]
        return (covered * (self.time + 1 - self.last)).sum(axis=(1, 2)).reshape(len(TURNS), -1)


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, mode, speeds):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = four_post_trial.RULES["taper"]
        self.mode = mode
        self.coverage = Coverage(mode == "pair") if mode != "pause" else None
        self.initial = None
        self.seen = False
        self.switch = None
        self.forecasts = []

    def decide(self, o, teacher, previous, proposed):
        command, reason = super().decide(o, teacher, previous, proposed)
        self.seen |= bool(o["seen"][0])
        if self.seen or self.start[0] >= 0 or proposed[0, 3] > 0.:
            return command, reason
        yaw = o["heading"][0]
        if self.initial is None:
            self.initial = yaw
        if self.coverage is not None:
            self.coverage.observe(o["pos"][0], yaw, o["walls"][0])
        second = len(self.views)
        if self.switch is None and self.trigger is not None and abs(yaw - self.initial) >= math.tau:
            self.switch = second
        if self.switch is not None:
            if self.mode == "pause":
                if not (second - self.switch) % 2:
                    command[0, 0] = 0.
            else:
                scores = self.coverage.scores(previous[0, 0])
                self.forecasts.append(scores)
                command[0, 0] = sonar_route.turn(TURNS[scores.argmax() // len(TURNS)])
        return command, reason
