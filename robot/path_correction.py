"""Exp318. CARE's waypoint correction on frozen sectors, not its perception or navigation stack."""
from collections import deque
import math

import numpy as np

from spider import forage2d, sonar_route

KEEP = 4
CELL = .02
ARMS = ("turn", "repel", "remember")


def axes(heading):
    c, s = math.cos(heading), math.sin(heading)
    return np.array([[c, -s], [s, c]])


def endpoints(walls):
    x = walls * np.cos(forage2d.WALL_ANGLES)
    y = walls * np.sin(forage2d.WALL_ANGLES)
    valid = (x > 0.) & (x <= 1.) & (walls < forage2d.WALL_REACH)
    return np.column_stack((x[valid] + forage2d.CAMERA_X, y[valid]))


def recent(history, now, pos, heading):
    """Odometry frame to body frame. The newest reading of a cell replaces, not reinforces, older ones."""
    cells = {}
    transform = axes(heading)
    for stamp, points in history:
        age = now - stamp
        if 0. <= age <= KEEP:
            local = (points - pos) @ transform
            weight = 2. ** (-age / 2.)
            for point, index in zip(local, np.rint(local / CELL).astype(int)):
                cells[tuple(index)] = (*point, weight)
    return np.array(list(cells.values())).reshape(-1, 3)


def rotation(waypoint, sites):
    """CARE, Kim et al. (CoRL 2025), section 3.2. Use the direction in the released implementation."""
    delta = waypoint - sites[:, :2]
    distance = np.linalg.norm(delta, axis=1)
    keep = (distance >= 1e-6) & (distance <= 1.)
    force = (sites[keep, 2] / distance[keep] ** 4) @ delta[keep]
    if not force.any():
        return 0.
    return np.clip(math.atan2(force[1], force[0]), -math.pi / 4, math.pi / 4)


def adjust(command, speeds, sites):
    if command[1] <= 0.:
        return 0., False
    scale = np.array([speeds[0], speeds[2]])
    point = command[1:] * scale
    angle = rotation(point, sites)
    point = axes(angle) @ point
    desired = math.atan2(point[1], point[0])
    if abs(desired) > math.pi / 6:
        command[:] = sonar_route.turn(desired), 0., 0.
        return angle, True
    if angle:
        moved = point / scale
        command[1:] = moved / max(1., np.max(np.abs(moved)))
    return angle, False


class Correction:
    def __init__(self, arm, speeds):
        if arm not in ("region", *ARMS):
            raise ValueError(arm)
        self.arm, self.speeds = arm, speeds
        self.history = deque(maxlen=KEEP + 1)
        self.log = []

    def __call__(self, observation, command):
        o = observation
        now, pos, heading = o["time"], o["pos"][0], o["heading"][0]
        sites = np.empty((0, 3))
        if self.arm in ("repel", "remember"):
            points = np.empty((0, 2))
            if o["frame_fresh"][0] and 0. <= o["frame_age"][0] < .5:
                points = endpoints(o["walls"][0])
            if self.arm == "repel":
                self.history.clear()
            self.history.append((now, pos + points @ axes(heading).T))
            sites = recent(self.history, now, pos, heading)
        proposed = command.copy()
        angle, turn = (0., False) if self.arm == "region" else adjust(command, self.speeds, sites)
        self.log.append((*proposed, angle, turn, len(sites), np.count_nonzero(sites[:, 2] < 1.),
                         np.any(proposed != command)))
