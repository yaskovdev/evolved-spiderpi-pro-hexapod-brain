"""Exp352. Check sampled bounds from vertices and echo distances by clipping in complex coordinates."""
from itertools import product

import mujoco
import numpy as np

from robot import gait_envelope, return_body
from spider import world2d


def calibration(path):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["commands"], gait_envelope.COMMANDS)
        np.testing.assert_array_equal(z["names"], gait_envelope.NAMES)
        poses, boxes = z["poses"], z["boxes"]
    if poses.shape != (27, 126, 27) or not np.isfinite(poses).all():
        raise ValueError("incomplete calibration walks")
    np.testing.assert_array_equal(poses[:, 0], np.tile(poses[0, 0], (27, 1)))
    room = return_body.Room(dict(dx=3., dy=0., heading=0.), 3520000, "clear", "ordinary")
    m = room.physics()
    d = mujoco.MjData(m)
    coords, rotations = [], []
    for q in poses.reshape(-1, poses.shape[-1]):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        coords.append(d.geom_xpos.copy())
        rotations.append(d.geom_xmat.copy())
    xyz = np.stack(coords) - poses.reshape(-1, 1, poses.shape[-1])[:, :, :3]
    axes = np.stack(rotations).reshape(len(coords), m.ngeom, 3, 3)
    w, x, y, z = poses.reshape(-1, poses.shape[-1])[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    parts = {k: [] for k in gait_envelope.NAMES}
    for i in np.flatnonzero(m.geom_contype == 2):
        g = m.geom(i)
        name = g.name or m.body(m.geom_bodyid[i]).name
        key = "body" if name in ("arm", "body") else name.split("_")[0]
        if name in ("arm", "body"):
            ends, r = list(product(*zip(-g.size, g.size))), 0.
        elif name.endswith("_foot"):
            ends, r = [(0., 0., 0.)], g.size[0]
        else:
            ends, r = [(0., 0., h) for h in (-g.size[1], g.size[1])], g.size[0]
        vertices = xyz[:, i, None, :] + np.asarray(ends) @ axes[:, i].transpose(0, 2, 1)
        p = (vertices[:, :, 0] + 1j * vertices[:, :, 1]) * np.exp(-1j * yaw[:, None])
        parts[key].append([[p.real.min() - r, p.imag.min() - r], [p.real.max() + r, p.imag.max() + r]])
    for box, group in zip(boxes, parts.values(), strict=True):
        limits = np.asarray(group)
        expected = [limits[:, 0].min(axis=0), limits[:, 1].max(axis=0)]
        np.testing.assert_allclose(box, expected, rtol=0., atol=1e-12)
    return boxes


def distances(samples, path, boxes):
    x, y, yaw, r = samples.T
    keep = (0. < r) & (r < world2d.SONAR_MAX)
    echoes = x - x[-1] + 1j * (y - y[-1]) + (world2d.SONAR_X + r) * np.exp(1j * yaw)
    points = echoes[keep] * np.exp(-1j * yaw[-1])
    a, b, h = path.T
    local = (points[:, None] - (a + 1j * b)) * np.exp(-1j * h)
    u, v = local.real.ravel(), local.imag.ravel()

    def signed(lo, hi):
        closest = np.hypot(u - u.clip(lo[0], hi[0]), v - v.clip(lo[1], hi[1]))
        inside = np.minimum.reduce([u - lo[0], hi[0] - u, v - lo[1], hi[1] - v])
        return (closest - inside.clip(min=0.)).min(initial=np.inf)

    return (np.abs(local).min(initial=np.inf) - .28,
            signed(boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)),
            min(signed(*part) for part in boxes))
