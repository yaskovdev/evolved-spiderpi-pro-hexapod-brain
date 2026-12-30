"""Exp325. Compare a fixed visual detour with straight under competing causes of a floor return."""
from itertools import product
import math

import numpy as np

from robot import path_correction, return_scan, visual_route
from spider import forage2d, landing, sonar_route, world2d

ARMS = ("centre", "spread")
SHIFTS = np.array([(0, 0), *(p for p in product((-1, 0, 1), repeat=2) if any(p))])
ERROR = 2 * math.hypot(forage2d.MEASURED_PLACE, forage2d.MEASURED_FRAME)


def edges(poses, axis, distance):
    """One disc in odometry coordinates per hypothesis, viewed from all five lens positions."""
    offsets = SHIFTS * [.08, math.tan(math.radians(4.))]
    centres = poses[-1, :2] + distance * (offsets + [1., 0.]) @ path_correction.axes(axis).T
    yaw = poses[:, 2]
    lens = poses[:, :2] + forage2d.CAMERA_X * np.column_stack((np.cos(yaw), np.sin(yaw)))
    rays = np.clip(forage2d.sub_angles(9), -forage2d.FIELD, forage2d.FIELD)
    angles = yaw[:, None, None] + rays
    relative = centres[:, None] - lens
    shape = (len(centres), *angles.shape)
    xy = np.broadcast_to(relative[:, :, None, None, :], (*shape, 2)).reshape(-1, 1, 2)
    heading = np.broadcast_to(angles, shape).ravel()
    ranges = world2d.nearest_hit(np.zeros((len(heading), 2)), heading, world2d.SONAR_MAX, xy,
                                 np.array([landing.DISC]), 0., offset=0.)
    return ranges.reshape(shape).min(axis=-1)


def compatible(walls, ranges):
    valid = (walls > 0.) & (walls < forage2d.WALL_REACH) & (ranges < forage2d.WALL_REACH)
    clipped = walls <= forage2d.WALL_NEAR + .0005
    low = ranges * (1. + forage2d.MEASURED_BIAS - ERROR)
    high = ranges * (1. + forage2d.MEASURED_BIAS + ERROR)
    return valid & (low <= walls) & (clipped | (walls <= high))


def alternatives(samples, walls, omit, axis, distance, echoes, proposal, original):
    """Remove reports, not grid cells. A previous visit to the same cell can now survive."""
    costs = []
    cache = {np.zeros_like(walls, bool).tobytes(): original}
    for mask in omit:
        key = mask.tobytes()
        if key not in cache:
            other = np.where(mask, forage2d.WALL_REACH, walls)
            cells = visual_route.grid(samples, other, axis, True)
            cache[key] = visual_route.costs(distance, echoes, cells)
        costs.append(cache[key] if proposal is None else cache[key][[0, proposal]])
    return np.array(costs)


def table(samples, walls, axis, distance, echoes, original, *, centre):
    """The path can aim off centre. Only the unshifted landmark predicts the floor returns."""
    poses = samples[return_scan.RATE - 1::return_scan.RATE, :3]
    omit = compatible(walls, edges(poses, *centre))
    other = alternatives(samples, walls, omit, axis, distance, echoes, None, original)
    return omit, np.vstack((original, other))


class Scan(visual_route.Scan):
    def __init__(self, arm, speeds):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("memory", speeds)
        self.rule = arm
        self.proposal = None
        self.omit = self.comparison = None
        self.keep = dict.fromkeys(ARMS, False)

    def choose(self, i, points):
        axis, distance = self.axis[i], self.distance[i]
        bend = super().choose(i, points)
        if not len(self.costs) or not bend:
            return bend
        self.proposal = bend
        index = sonar_route.OFFSETS.index(bend)
        samples, walls = np.asarray(self.buffer), np.asarray(self.walls)
        echoes = points[:, :2] @ path_correction.axes(self.axis[i] - axis)
        self.omit, costs = table(samples, walls, self.axis[i], self.distance[i], echoes, self.costs,
                                 centre=(axis, distance))
        self.comparison = costs[1:, [0, index]]
        original = self.costs[index] < self.costs[0]
        better = self.comparison[:, 1] < self.comparison[:, 0]
        self.keep = dict(centre=bool(original and better[0]), spread=bool(original and better.all()))
        return bend if self.keep[self.rule] else 0.
