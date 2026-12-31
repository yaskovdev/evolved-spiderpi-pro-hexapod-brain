"""Exp371. Check sampled probes with native 3D distances rather than projected segments."""
import math
from functools import lru_cache

import mujoco
import numpy as np

from robot import gait_envelope, leg_reach as reach
from spider import model

WALLS = range(2, len(reach.NORMALS), 7)
POSTS = range(1, len(reach.POSTS), 19)


@lru_cache(maxsize=1)
def scene():
    spec = mujoco.MjSpec.from_string(model.build_xml())
    for i in WALLS:
        a = reach.ANGLES[i]
        spec.worldbody.add_geom(name=f"wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[*(.52 * reach.NORMALS[i]), .2], size=[.02, .6, .6],
                                quat=[math.cos(a / 2), 0., 0., math.sin(a / 2)], contype=0, conaffinity=0)
    for i in POSTS:
        spec.worldbody.add_geom(name=f"post{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*reach.POSTS[i], .2], size=[reach.RADIUS, .6, 0.], contype=0, conaffinity=0)
    return spec.compile()


def check(angles, shape):
    m = scene()
    d = mujoco.MjData(m)
    ids = [i for i, part in gait_envelope.shapes(m) if part >= 3]
    walls, posts = shape

    def gap(name):
        j = m.geom(name).id
        return min(mujoco.mj_geomDistance(m, d, i, j, 2., None) for i in ids)

    for t in (0, len(angles) // 2, len(angles) - 1):
        d.qpos[7:] = angles[t]
        mujoco.mj_fwdPosition(m, d)
        native = np.array([gap(f"wall{i}") for i in WALLS])
        np.testing.assert_allclose(.5 - native, walls[t, WALLS], atol=1e-5, rtol=0.)
        native = np.array([gap(f"post{i}") for i in POSTS])
        # A union's penetration depth is not the distance needed to leave the union.
        np.testing.assert_array_equal(native <= 0., posts[t, POSTS] <= 0.)
        np.testing.assert_allclose(native.clip(min=0.), posts[t, POSTS].clip(min=0.), atol=1e-5, rtol=0.)
