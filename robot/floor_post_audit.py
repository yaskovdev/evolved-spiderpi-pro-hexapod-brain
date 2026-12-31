"""Exp372. Check the projected moving legs against stationary, upright MuJoCo cylinders."""
import math
from functools import lru_cache

import mujoco
import numpy as np

from robot import floor_post as post, gait_envelope, leg_reach as reach
from spider import model

SAMPLE = range(1, len(post.SITES), 39)


@lru_cache(maxsize=1)
def scene():
    spec = mujoco.MjSpec.from_string(model.build_xml())
    for i in SAMPLE:
        spec.worldbody.add_geom(name=f"post{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*post.SITES[i], .2], size=[reach.RADIUS, .6, 0.], contype=0, conaffinity=0)
    m = spec.compile()
    return m, [i for i, part in gait_envelope.shapes(m) if part >= 3], [m.geom(f"post{i}").id for i in SAMPLE]


def check(angles, poses, projected):
    m, legs, posts = scene()
    d = mujoco.MjData(m)
    for k in (0, len(poses) // 2, len(poses) - 1):
        x, y, yaw = poses[k]
        d.qpos[:2] = x, y
        d.qpos[3:7] = math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)
        d.qpos[7:] = angles[k]
        mujoco.mj_fwdPosition(m, d)
        native = np.array([min(mujoco.mj_geomDistance(m, d, i, j, 2., None) for i in legs) for j in posts])
        planar = projected[k, SAMPLE]
        np.testing.assert_array_equal(native <= 0., planar <= post.EPS)
        np.testing.assert_allclose(native.clip(min=0.), planar.clip(min=0.), atol=1e-5, rtol=0.)
