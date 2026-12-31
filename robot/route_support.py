"""Exp414. Which parts of each proposed path were covered by delivered range reports?"""
import math

import numpy as np
from numba import njit

from robot import blank_turn, early_routes, path_correction, rank_routes, return_scan, target_search
from spider import forage2d, sonar_route, step_guard, world2d

METHODS = ("sweep", "history")
BAND = .06


def sites(distance, bend):
    offsets = np.array([(bend, bend / 2), *early_routes.PATHS.values()])
    path = np.zeros((len(offsets), 4, 2))
    path[:, :, 0] = distance * np.array([0., .25, .75, 1.])
    path[:, 1:3, 1] = offsets
    step = np.diff(path, axis=1)
    normal = step[:, :, ::-1] * [-1., 1.] / np.linalg.norm(step, axis=-1, keepdims=True)
    mid = path[:, :-1, None, :] + step[:, :, None, :] * np.array([.125, .375, .625, .875])[:, None]
    return mid[:, :, None] + normal[:, :, None, None, :] * np.array([-.24, 0., .24])[:, None, None]


def beams(poses, offset, angles, low, high, reach):
    yaw = poses[:, 2]
    origin = poses[:, :2] + offset * np.column_stack((np.cos(yaw), np.sin(yaw)))
    i, j = np.nonzero((high > 0.) & (high < reach))
    direction = yaw[i] + angles[j]
    return np.column_stack((origin[i], np.cos(direction), np.sin(direction), low[i, j], high[i, j]))


@njit(cache=True)
def support(points, rays, half):
    """A distant return and a near one can both be present. A repeat is not another vote."""
    out = np.zeros((len(points), 4), np.uint8)
    limit = math.cos(half)
    for i, (x, y) in enumerate(points):
        out[i, 3] = 1
        for u, v, c, s, low, high in rays:
            dx, dy = x - u, y - v
            distance = math.sqrt(dx * dx + dy * dy)
            if not distance or c * dx + s * dy < limit * distance:
                continue
            out[i, 3] = 0
            if high < distance - BAND:
                out[i, 0] = 1
            elif low > distance + BAND:
                out[i, 2] = 1
            else:
                out[i, 1] = 1
    return out


def coverage(samples, walls, axis, distance, bend, method):
    if method not in METHODS or len(samples) != 1 + len(walls) * return_scan.RATE:
        raise ValueError("expected paired ranges and poses")
    # Place the lens one poll before each decision, including the last one.
    camera = samples[return_scan.RATE - 1::return_scan.RATE]
    if method == "sweep":
        samples = samples[-return_scan.BLOCK:]
        walls, camera = (x[-len(return_scan.LOOKS):] for x in (walls, camera))
    echo = samples[:, 3:4]
    sonar = beams(samples, world2d.SONAR_X, np.zeros(1), echo, echo, world2d.SONAR_MAX)
    lower = np.where(walls <= forage2d.WALL_NEAR + .0005, step_guard.LEG_EDGE, walls)
    angles = forage2d.WALL_ANGLES
    vision = beams(camera, forage2d.CAMERA_X, angles, lower, walls, forage2d.WALL_REACH)
    grid = sites(distance, bend)
    points = grid.reshape(-1, 2) @ path_correction.axes(axis).T + samples[-1, :2]
    result = []
    for rays, half in ((sonar, sonar_route.BEARINGS[-1]), (vision, (angles[1] - angles[0]) / 2)):
        flags = support(points, rays, half).reshape(*grid.shape[:-1], 4)
        result.append(flags.mean(axis=-2).reshape(len(grid), -1))
    return np.column_stack(result)


def inputs(scan, samples, walls, method):
    if method == "paired":
        return scan.inputs
    extra = coverage(samples, walls, scan.axis[0], scan.distance[0], scan.original, method)
    return np.column_stack((scan.inputs, extra))


class Scan(blank_turn.Scan):
    def __init__(self, speeds, move, predictor, method="history"):
        super().__init__(speeds, "reveal")
        self.move, self.predictor, self.support_method = move, predictor, method
        self.ranges = []
        self.inputs = self.choice = None

    def decide(self, o, teacher, previous, proposed):
        self.ranges.append(o["walls"][0].copy())
        if self.move:
            return super().decide(o, teacher, previous, proposed)
        return target_search.BeforeMark.decide(self, o, teacher, previous, proposed)

    def choose(self, i, points):
        centre = self.axis[i], self.distance[i]
        self.original = super().choose(i, points)
        self.inputs = rank_routes.features(len(self.ranges), centre, (self.axis[i], self.distance[i]),
                                           self.goal, self.original, points, np.asarray(self.buffer),
                                           np.asarray(self.walls))
        self.inputs = inputs(self, np.asarray(self.polls), np.asarray(self.ranges), self.support_method)
        self.choice = self.select(self.predictor(self.inputs))
        if self.choice == "spinhold":
            return self.original
        first, second = early_routes.PATHS[self.choice]
        self.second_fraction = second / first if first else 0.
        return first

    def select(self, scores):
        return rank_routes.select(scores)
