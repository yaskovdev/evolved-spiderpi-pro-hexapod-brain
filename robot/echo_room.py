"""Exp312. The measured patch of floor. Metres, x right and y up, heading in degrees."""
import math

import mujoco
import numpy as np

from robot.return_body import ray_echo
from spider import landing, sonar_route, world2d

FEET = np.array([(355, 1067), (484, 1054), (633, 1065), (750, 1071), (906, 1077)])
PATCH = np.array([(100, 990), (1060, 210)])
LEG, TOL = .025, .08


class Box:
    """The measured face runs left to right. The box extends away from the mat."""

    def __init__(self, left, right, depth):
        along = right - left
        width = np.linalg.norm(along)
        x, y = along / width
        self.axes = np.array([[x, -y], [y, x]])
        self.half = .5 * np.array([width, depth])
        self.centre = left + self.axes @ self.half

    def corners(self):
        return self.centre + (self.half * [[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ self.axes.T

    def gap(self, points):
        excess = np.abs((points - self.centre) @ self.axes) - self.half
        return np.linalg.norm(np.maximum(0., excess), axis=1).min()

    def add(self, world, name):
        angle = math.atan2(self.axes[1, 0], self.axes[0, 0])
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[*self.centre, .25],
                       size=[*self.half, .25], quat=[math.cos(angle / 2), 0., 0., math.sin(angle / 2)])


def origin(pose):
    h = math.radians(pose[2])
    return pose[:2] + world2d.SONAR_X * np.array([math.cos(h), math.sin(h)]), h


class Scene:
    def __init__(self, scale, disc):
        px = np.array([scale, -scale])
        self.patch, self.legs, self.disc = PATCH * px, FEET * px, disc
        self.boxes = (Box(px * [0, 430], px * [462, 430], 285 * scale),
                      Box(px * [730, 398], px * [906, 424], 215 * scale))
        spec = mujoco.MjSpec()
        for i, box in enumerate(self.boxes):
            box.add(spec.worldbody, f"box{i}")
        for i, p in enumerate(self.legs):
            spec.worldbody.add_geom(name=f"foot{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    pos=[*p, .25], size=[LEG, .25, 0.])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)

    def echo(self, pose):
        xy, h = origin(pose)
        return ray_echo(self.m, self.d, np.r_[xy, .16], (math.cos(h), math.sin(h), 0.))

    def gaps(self, pose, echo):
        """Upper bounds on distance from the continuous arc. Refine until every 8 cm decision is certain."""
        xy, h = origin(pose)
        half = sonar_route.BEARINGS[-1]
        n = 256
        while n <= 2 ** 18:
            a = h + np.linspace(-half, half, n + 1)
            p = xy + echo * np.column_stack((np.cos(a), np.sin(a)))
            box = min(b.gap(p) for b in self.boxes)
            leg = np.linalg.norm(p[:, None] - self.legs, axis=2).min() - LEG
            disc = np.linalg.norm(p - self.disc, axis=1).min() - landing.DISC
            outside = min((p - self.patch[0]).min(), (self.patch[1] - p).min())
            # Distance to a set changes by at most the distance to the nearest sampled point.
            error = echo * half / n
            gaps = np.maximum(0., [box, leg, disc, outside])
            if not np.any((gaps > TOL) & (gaps - error <= TOL)):
                return dict(zip(("box", "leg", "disc", "outside"), gaps, strict=True), error=error)
            n *= 2
        raise ValueError("ambiguous arc at the tolerance boundary")
