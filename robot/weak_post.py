"""Exp351. A weak post can shadow a ray even when it supplies no range."""
import math

import mujoco
import numpy as np

from robot import slide_body
from spider import world2d

MODES = ("shadow", "angle", "late", "both", "burst", "mixed")
BURST = (.555, .520, .500, .453, .435)
LIMIT = math.cos(math.pi / 8)


def accepts(mode, distance, cosine):
    if mode == "shadow":
        return False
    if mode in ("angle", "both", "mixed") and cosine <= LIMIT:
        return False
    return mode not in ("late", "both", "mixed") or distance < .40


def sound(m, d, origin, axis, groups, mode):
    hit, normal = np.empty(1, np.int32), np.empty(3)
    x, y, z = axis
    best = world2d.SONAR_MAX
    for angle in world2d.SONAR_RAYS:
        c, s = math.cos(angle), math.sin(angle)
        ray = np.array([c * x - s * y, s * x + c * y, z])
        r = mujoco.mj_ray(m, d, origin, ray, groups, 1, -1, hit, normal)
        if 0. < r < best and (m.geom_group[hit[0]] != 2 or accepts(mode, r, -ray @ normal)):
            best = r
    return best


class Body(slide_body.Body):
    def __init__(self, room, seconds):
        super().__init__(room, seconds)
        self.mode = room.condition
        if self.mode not in (*MODES, "ordinary", "silent"):
            raise ValueError(self.mode)
        self.initial_disc = room.initial_disc
        self.burst = None

    def echo(self):
        mujoco.mj_forward(self.m, self.d)
        origin = self.d.site_xpos[self.sonar]
        axis = self.d.site_xmat[self.sonar].reshape(3, 3)[:, 2]
        raw = sound(self.m, self.d, origin, axis, self.groups, self.mode)
        if self.mode in ("burst", "mixed"):
            delta = self.initial_disc + self.d.qpos[25:27] - origin[:2]
            bearing = math.atan2(axis[0] * delta[1] - axis[1] * delta[0], axis[:2] @ delta)
            if self.burst is None and np.linalg.norm(delta) <= .75 and abs(bearing) <= math.radians(16.):
                self.burst = iter(BURST)
            if self.burst is not None:
                raw = min(raw, next(self.burst, world2d.SONAR_MAX))
        return raw
