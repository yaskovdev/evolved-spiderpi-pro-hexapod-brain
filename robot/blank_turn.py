"""Exp412. Change the viewpoint once, after a complete search turn without a usable report."""
import math

import numpy as np
from numba import njit

from robot import four_post_trial, path_correction, return_scan, route_menu, target_search, visual_route
from spider import forage2d, sonar_route, step_guard, world2d

ARMS = ("pause", "space", "reveal")
SIDES = (1, -1)
TRAVEL = (.05, .10)


@njit(cache=True)
def visible(centres, sites, shift):
    """Imagine facing each candidate in turn, from the shifted lens to the candidate."""
    result = np.zeros(len(centres), np.bool_)
    for i, (x, y) in enumerate(centres):
        y -= shift
        length = math.hypot(x, y)
        if not forage2d.MAT_NEAR <= length - forage2d.CAMERA_X < forage2d.REACH:
            continue
        c, s = x / length, y / length
        for a, b in sites:
            b -= shift
            t = max(forage2d.CAMERA_X, min(length, a * c + b * s))
            if (a - t * c) ** 2 + (b - t * s) ** 2 < .06 ** 2:
                break
        else:
            result[i] = True
    return result


def views(samples, walls):
    poses = samples[return_scan.RATE::return_scan.RATE, :3]
    if len(poses) != len(walls):
        raise ValueError("unpaired sectors and gyro")
    yaw = poses[:, 2] - .2 * np.diff(poses[:, 2], prepend=poses[0, 2])
    return poses[:, :2], yaw, walls


def within(bearing, side, degrees):
    return np.cos(bearing - side * math.pi / 2) >= math.cos(math.radians(degrees))


def allowed(samples, camera, previous):
    x, y, yaw = samples[-1, :3]
    _, angles, walls = camera
    direction = angles[:, None] + forage2d.WALL_ANGLES - yaw
    clipped = (walls > 0.) & (walls <= forage2d.WALL_NEAR + .0005)
    echoes = samples[:, 3]
    valid = (echoes > 0.) & (echoes < world2d.SONAR_MAX)
    facing = samples[:, 2] - yaw
    arcs = sonar_route.arcs(samples, x, y, yaw)
    gaps = {}
    for side in SIDES:
        if np.count_nonzero(valid & (echoes >= .50) & within(facing, side, 20)) < 2:
            continue
        if (np.any(valid & (echoes < .40) & within(facing, side, 40))
                or np.any(clipped & within(direction, side, 20))):
            continue
        gap = step_guard.clearance(arcs, previous, 0., 0., .5 * side, 8)
        if gap > -np.inf:
            gaps[side] = gap
    return gaps, arcs


def gains(samples, camera, arcs, sides):
    pos, headings, walls = camera
    x, y, yaw = samples[-1, :3]
    points = np.vstack([visual_route.sites(w) @ path_correction.axes(h).T + p
                        for p, h, w in zip(pos, headings, walls, strict=True)])
    sectors = (points - [x, y]) @ path_correction.axes(yaw)
    echoes = arcs.reshape(-1, len(sonar_route.BEARINGS), 3)[:, sonar_route.BEARINGS == 0., :2].reshape(-1, 2)
    result = {s: [] for s in sides}
    for sites in (echoes, np.vstack((echoes, sectors))):
        hidden = target_search.CENTRES[~visible(target_search.CENTRES, sites, 0.)]
        for side in sides:
            result[side].extend(int(visible(hidden, sites, side * length).sum()) for length in TRAVEL)
    return result


def choose(gaps, scores):
    if not gaps:
        return None
    return max(gaps, key=lambda s: (min(scores[s]), sum(scores[s]), gaps[s], s))


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, mode):
        if mode not in ARMS:
            raise ValueError(mode)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = four_post_trial.RULES["taper"]
        self.mode = mode
        self.polls, self.sectors = [], []
        self.lateral = {}
        self.tried = self.side = None
        self.seen = False
        self.gaps, self.scores = {}, {}

    def check_step(self, i, heading):
        return self.tried is None and abs(heading - self.polls[return_scan.RATE][2]) >= math.tau

    def select_step(self, samples, camera, arcs):
        if not self.gaps:
            return None
        if self.mode == "reveal":
            self.scores = gains(samples, camera, arcs, self.gaps)
            return choose(self.gaps, self.scores)
        if self.mode == "space":
            return max(self.gaps, key=self.gaps.get)
        return 0

    def decide(self, o, teacher, previous, proposed):
        i = len(self.records)
        action, reason = super().decide(o, teacher, previous, proposed)
        self.seen |= bool(o["seen"][0])
        if self.seen or self.start[0] >= 0 or proposed[0, 3] > 0.:
            return action, reason
        self.sectors.append(o["walls"][0].copy())
        if self.trigger is None:
            return action, reason
        if self.check_step(i, o["heading"][0]):
            self.tried = i
            samples = np.asarray(self.polls)
            camera = views(samples, np.asarray(self.sectors))
            self.gaps, arcs = allowed(samples, camera, previous[0])
            self.side = self.select_step(samples, camera, arcs)
        if self.side is None or i > self.tried + 1:
            return action, reason
        if self.side and i > self.tried:
            arcs = sonar_route.arcs(np.asarray(self.polls), *o["pos"][0], o["heading"][0])
            if step_guard.clearance(arcs, previous[0], 0., 0., .5 * self.side) == -np.inf:
                return action, reason
        if self.side:
            self.lateral[i] = .5 * self.side
        action[0] = 0., 0., .5 * self.side
        return action, reason
