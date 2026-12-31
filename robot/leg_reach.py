"""Exp371. Measure the six legs in a level body frame, not along a world trajectory."""
import math

import mujoco
import numpy as np
from numba import njit

from robot import envelope_route, gait_envelope, joint_travel, return_body
from robot.sim_robot import B, K
from spider import model, world2d

ANGLES = np.radians(np.arange(0, 360, 5))
NORMALS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
POSTS = (NORMALS[::2, None, :] * np.arange(18, 36)[None, :, None] / 100).reshape(-1, 2)
RADIUS = .025
HZ = return_body.HZ


def readings(angles):
    """Emulate the two alternating groups, including the unpolled half at tick zero."""
    pulses = return_body.pulses(angles)
    for k in (0, 1):
        pulses[k + 1::2, k::2] = pulses[k:-1:2, k::2]
    pulses[0, 1::2] = return_body.pulses(np.ravel(model.stand_pose()))[1::2]
    return pulses


def reconstruct(pulses):
    joint_travel.alternated(pulses)
    end = 1 + (len(pulses) - 2) // HZ * HZ
    held = (pulses[1:end] - B) / K
    middle = held.copy()
    for k in (0, 1):
        following = (pulses[2 + k:end + 1:2, k::2] - B[k::2]) / K[k::2]
        middle[k::2, k::2] = (held[k::2, k::2] + following) / 2
    return dict(held=held, middle=middle)


def links(angles):
    """In projection each capsule is a segment with round ends, each foot a zero-length one."""
    m, _, _ = joint_travel.geometry()
    d = mujoco.MjData(m)
    ids = [i for i, part in gait_envelope.shapes(m) if part >= 3]
    if len(ids) != 24 or not np.isin(m.geom_type[ids], [mujoco.mjtGeom.mjGEOM_CAPSULE,
                                                       mujoco.mjtGeom.mjGEOM_SPHERE]).all():
        raise ValueError("expected three capsules and a foot per leg")
    result = np.empty((len(angles), len(ids), 2, 2))
    for t, q in enumerate(angles):
        d.qpos[7:] = q
        mujoco.mj_fwdPosition(m, d)
        centre = d.geom_xpos[ids, :2]
        half = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :2, 2] * m.geom_size[ids, 1:2]
        result[t, :, 0] = centre - half
        result[t, :, 1] = centre + half
    return result, m.geom_size[ids, 0]


@njit(cache=True)
def distances(segments, radii, points):
    gaps = np.full((len(segments), len(points)), np.inf)
    for t in range(len(segments)):
        for i in range(len(radii)):
            ax, ay = segments[t, i, 0]
            dx, dy = segments[t, i, 1, 0] - ax, segments[t, i, 1, 1] - ay
            length2 = dx * dx + dy * dy
            for j in range(len(points)):
                x, y = points[j, 0] - ax, points[j, 1] - ay
                s = min(1., max(0., (x * dx + y * dy) / length2)) if length2 else 0.
                gap = math.sqrt((x - s * dx) ** 2 + (y - s * dy) ** 2) - radii[i]
                gaps[t, j] = min(gaps[t, j], gap)
    return gaps


def probes(angles):
    segments, radii = links(angles)
    wall = ((segments @ NORMALS.T).max(axis=2) + radii[None, :, None]).max(axis=1)
    return wall, distances(segments, radii, POSTS) - RADIUS


def fixed(calibration):
    with np.load(calibration) as z:
        np.testing.assert_array_equal(z["names"], gait_envelope.NAMES)
        boxes = z["boxes"][3:]
    corners = np.where(NORMALS >= 0., boxes[:, 1, None], boxes[:, 0, None])
    wall = (corners * NORMALS).sum(axis=2).max(axis=0)
    post = envelope_route.rectangle(POSTS, boxes).min(axis=1) - RADIUS
    circle = np.full(len(NORMALS), world2d.RADIUS), np.linalg.norm(POSTS, axis=1) - world2d.RADIUS - RADIUS
    stand = probes(np.ravel(model.stand_pose())[None])
    return dict(stand=stand, parts=(wall[None], post[None]), circle=tuple(v[None] for v in circle))


def blocks(shape):
    wall, post = shape
    if len(wall) == 1:
        return shape
    return wall.reshape(-1, HZ, len(NORMALS)).max(axis=1), post.reshape(-1, HZ, len(POSTS)).min(axis=1)
