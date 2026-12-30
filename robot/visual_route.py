"""Exp323. Use the scan's sector reports when the sounder proposes going straight."""
import numpy as np

from robot import echo_clock, path_correction, return_scan, route_forecast
from spider import forage2d, sonar_route, step_guard

ARMS = ("fresh", "memory")


def sites(walls):
    """A near-limit reading leaves the depth unresolved between the leg edge and the limit."""
    valid = (walls > 0.) & (walls < forage2d.WALL_REACH)
    clipped = valid & (walls <= forage2d.WALL_NEAR + .0005)
    point = valid & ~clipped
    angle = np.r_[forage2d.WALL_ANGLES[point], np.tile(forage2d.WALL_ANGLES[clipped], 3)]
    depth = np.r_[walls[point], np.linspace(step_guard.LEG_EDGE[clipped], walls[clipped], 3).ravel()]
    return np.column_stack((forage2d.CAMERA_X + depth * np.cos(angle), depth * np.sin(angle)))


def grid(samples, walls, axis, memory):
    poses = samples[return_scan.RATE - 1::return_scan.RATE, :3]
    if len(poses) != len(return_scan.LOOKS) or len(walls) != len(poses):
        raise ValueError("incomplete scan")
    history = []
    for t in range(0 if memory else len(poses) - 1, len(poses)):
        x, y, heading = poses[t]
        points = sites(walls[t]) @ path_correction.axes(heading).T + [x, y]
        history.append((t, points))
    return path_correction.recent(history, len(poses) - 1, poses[-1, :2], axis)


def costs(distance, echoes, cells):
    """Keep Region's worst sonar cost, never sum repeated observations of an obstacle."""
    xy = np.vstack((echoes, cells[:, :2]))
    initial = np.r_[np.full(len(echoes), .36), np.minimum(.36, np.linalg.norm(cells[:, :2], axis=1))]
    weight = np.r_[np.ones(len(echoes)), cells[:, 2]]
    scores = []
    for bend in sonar_route.OFFSETS:
        path = echo_clock.path(bend, distance)
        v = np.diff(path, axis=0)
        r = xy[:, None, :] - path[:-1]
        t = np.clip((r * v).sum(axis=2) / np.maximum(1e-12, (v * v).sum(axis=1)), 0., 1.)
        gap = np.linalg.norm(r - t[..., None] * v, axis=2).min(axis=1)
        cost = (weight * (initial - gap)).max(initial=0.)
        scores.append(np.linalg.norm(v, axis=1).sum() + 6 * cost)
    return np.array(scores)


class Scan(route_forecast.Selector):
    def __init__(self, arm, speeds):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(speeds, "simple", None)
        self.memory = arm == "memory"
        self.cells = np.empty((0, 3))
        self.costs = np.empty(0)

    def choose(self, i, points):
        original_axis = self.axis[i]
        bend = super().choose(i, points)
        if bend:
            return bend
        # Region can already have moved the destination even on a straight route.
        echoes = points[:, :2] @ path_correction.axes(self.axis[i] - original_axis)
        self.cells = grid(np.asarray(self.buffer), np.asarray(self.walls), self.axis[i], self.memory)
        self.costs = costs(self.distance[i], echoes, self.cells)
        if not len(self.cells):
            return 0.
        return sonar_route.OFFSETS[np.argmin(self.costs)]
