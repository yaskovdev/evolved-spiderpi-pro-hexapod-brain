"""Exp349. Compare the two sides of the narrowed path in the original disc frame."""
import math

import numpy as np

from robot import path_correction, return_scan, route_menu, target_search
from spider import sonar_route

RULES = ("mirror", "axis", "worst", "mean")


def reflected(goal):
    return 1 + (1 - goal) % len(return_scan.GOALS) if goal else 0


def margins(points, distance, goal, bend, fraction):
    """One minimum per side and common bearing, not one vote per ping."""
    end = np.array([distance, 0.])
    if goal:
        end += return_scan.GOALS[goal - 1]
    normal = np.array([-end[1], end[0]]) / np.linalg.norm(end)
    path = np.outer([0., .25, .75, 1.], end) + np.outer([0., bend, fraction * bend, 0.], normal)
    paths = np.stack((path, path * [1., -1.]))
    sites = points[:, :2].reshape(-1, len(sonar_route.BEARINGS), 2)
    delta = sites - paths[:, :-1, None, None, :]
    segments = np.diff(paths, axis=1)[:, :, None, None, :]
    t = (delta * segments).sum(axis=-1) / (segments * segments).sum(axis=-1)
    gap = np.linalg.norm(delta - np.clip(t, 0., 1.)[..., None] * segments, axis=-1)
    return gap.min(axis=(1, 2), initial=.36)


def preferences(gaps):
    mid = len(sonar_route.BEARINGS) // 2
    scores = dict(axis=gaps[:, mid], worst=gaps.min(axis=1), mean=gaps.mean(axis=1))
    return dict(mirror=True, **{k: bool(other > old + 1e-12) for k, (old, other) in scores.items()})


class Approach(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, rule):
        if rule not in RULES:
            raise ValueError(rule)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = .5
        self.side_rule = rule
        self.gaps = self.wide = None

    def choose(self, i, points):
        axis, distance = self.axis[i], self.distance[i]
        bend = super().choose(i, points)
        if not self.reduced:
            return bend
        self.gaps = margins(points, distance, self.goal, bend, self.second_fraction)
        self.wide = margins(points, distance, self.goal, 2 * bend, 1.)
        if not preferences(self.gaps)[self.side_rule]:
            return bend
        # Reflect the endpoint too. The two offsets are normal to the shifted goal, not the disc.
        self.goal = reflected(self.goal)
        if self.goal:
            x, y = return_scan.GOALS[self.goal - 1]
            self.shift[:] = path_correction.axes(axis) @ [x, y]
            self.axis[i] = axis + math.atan2(y, distance + x)
            self.distance[i] = math.hypot(distance + x, y)
        return -bend
