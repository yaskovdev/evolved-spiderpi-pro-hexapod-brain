"""Exp370. A body-frame travel correction using only the history available to the gait."""
from functools import lru_cache

import mujoco
import numpy as np

from robot import motion_replay
from robot.sim_robot import B, K
from spider import model

FITS = ("fit", "demand", "read")
METHODS = ("still", "gyro", "elapsed", *FITS)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c, -s, s, c), axis=-1).reshape(np.shape(c) + (2, 2))


def alternated(pulses):
    for k in (0, 1):
        np.testing.assert_array_equal(pulses[1 + k::2, k::2], pulses[k:-1:2, k::2])


def targets(demand):
    """At the read in tick k, only targets through k-1 have been sent."""
    stand = np.rint(np.ravel(model.stand_pose()) * K + B)
    previous = np.vstack((stand, demand[:-1]))
    held = previous.copy()
    held[0] = stand
    for k in (0, 1):
        held[1 + k::2, k::2] = previous[k:-1:2, k::2]
    return held


@lru_cache(maxsize=1)
def geometry():
    m = mujoco.MjModel.from_xml_string(model.build_xml())
    indices = [m.geom(name + "_foot").id for name, _, _ in model.LEGS]
    return m, m.geom_bodyid[indices], m.geom_pos[indices]


def feet(pulses):
    m, bodies, offsets = geometry()
    d = mujoco.MjData(m)
    d.qpos[:3] = 0.
    out = np.empty((len(pulses), 6, 3))
    for i, angles in enumerate((pulses - B) / K):
        d.qpos[7:25] = angles
        mujoco.mj_kinematics(m, d)
        axes = d.xmat[bodies].reshape(-1, 3, 3)
        out[i] = d.xpos[bodies] + np.einsum("kij,kj->ki", axes, offsets)
    return out


def step(points, yaw):
    """Return a lagged translation cue, not an assertion that any foot is planted."""
    height = points[:, :, 2]
    height = height - height.min(axis=1, keepdims=True)
    weight = np.exp(-np.maximum(height[1:-2], height[3:]) / .01)
    old = points[1:-2, :, :2] @ rotation(yaw[3:] - yaw[1:-2])
    delta = .5 * (old - points[3:, :, :2])
    cue = np.zeros((len(points), 2))
    cue[3:] = np.einsum("ki,kij->kj", weight / weight.sum(axis=1, keepdims=True), delta)
    return cue


def local_features(command, yaw_rate, demand, read):
    if not (len(command) == len(yaw_rate) == len(demand) == len(read)):
        raise ValueError("misaligned joint history")
    alternated(read)
    prior = motion_replay.odometry(command, yaw_rate, True)
    yaw = np.radians(prior[:, 2])
    axes = rotation(yaw[:-1])
    moves = np.einsum("ki,kij->kj", np.diff(prior[:, :2], axis=0), axes)
    base = np.column_stack((moves, .20 * np.diff(yaw)))
    features = {"fit": base}
    for name, pulses in (("read", read), ("demand", targets(demand))):
        features[name] = np.column_stack((base, step(feet(pulses), yaw[:-1])))
    return prior, axes, features


def world_terms(axes, features):
    # Each pair of output coefficient rows maps body-frame features to a local step.
    return {k: (axes[:, :, :, None] * f[:, None, None, :]).reshape(len(f), 2, -1)
            for k, f in features.items()}


def design(command, yaw_rate, demand, read):
    prior, axes, features = local_features(command, yaw_rate, demand, read)
    return prior, world_terms(axes, features)


def predict(command, yaw_rate, demand, read, weights):
    prior, terms = design(command, yaw_rate, demand, read)
    return corrected(command, yaw_rate, prior, terms, weights)


def corrected(command, yaw_rate, prior, terms, weights, names=FITS):
    paths = dict(still=np.zeros_like(prior), gyro=motion_replay.odometry(command, yaw_rate, False), elapsed=prior)
    for name in names:
        path = prior.copy()
        path[1:, :2] += np.cumsum(terms[name] @ weights[name], axis=0)
        paths[name] = path
    return paths


def intervals(track, ticks, shift=0.):
    from robot.return_body import HZ

    if not len(track):
        return
    for start in range(ticks // HZ):
        stamps = np.array([start, start + 1])
        idx = np.argmin(np.abs(track[:, 0, None] - stamps), axis=0)
        times = track[idx, 0]
        a, b = np.rint((times + shift) * HZ).astype(int)
        if np.all(np.abs(times - stamps) <= .10) and 0 <= a < b <= ticks:
            yield start, a, b, track[idx]


def arrays(values):
    return tuple(values[k] for k in ("command", "yaw_rate", "demand", "read"))
