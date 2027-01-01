"""Exp437. Rebuild the exposure, omitted reports and search requests independently of the controller."""
import numpy as np
from scipy.spatial.transform import Rotation

from robot import echo_clock, staged_audit
from spider import sonar_route


def original(track, log, seed, ages, mode):
    source = track["decision"].copy()
    n = len(source)
    if log.shape != (n, 7):
        raise ValueError("incomplete exposure record")
    if not n:
        return source
    ticks = source[:, 0].astype(int) - ages[:n]
    np.testing.assert_array_equal(log[:, 0], ticks)
    q = track["q"]
    axes = Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply([1., 0., 0.])
    yaw = np.unwrap(np.arctan2(axes[:, 1], axes[:, 0]))
    speeds = np.abs(np.degrees(yaw[ticks] - yaw[ticks - echo_clock.EVERY])) / .2
    np.testing.assert_allclose(log[:, 1], speeds, rtol=0., atol=1e-10)
    p = np.zeros(n)
    if mode == "random":
        p[1:] = .5
    elif mode != "base":
        p[1:] = -np.expm1(-np.log(2.) * (speeds[1:] / {"turn": 28., "strong": 14.}[mode]) ** 2)
    np.testing.assert_allclose(log[:, 2], p, rtol=0., atol=1e-11)
    drop = np.r_[False, np.random.default_rng([seed, 437]).random(n - 1) < p[1:]]
    np.testing.assert_array_equal(log[:, 3], drop)
    source[:, 1:4] = log[:, 4:]
    np.testing.assert_array_equal(track["decision"][:, 1:4], np.where(drop[:, None], 0., log[:, 4:]))
    return source


def requests(track, arm):
    views, queue = track["views"], track["queue"]
    active = np.flatnonzero(views[:, 1:3].any(axis=1))
    yaw = np.zeros(len(views))
    if not len(active):
        return yaw
    first = active[0]
    for i in range(first, len(views)):
        hold = track["decision"][i, 1] or arm == "pause" and i > first and queue[i - 1, 2] != 0.
        if not hold:
            yaw[i] = sonar_route.turn(views[i, 4]) / (2 if arm == "glide" else 1)
    sl = slice(first, len(views))
    np.testing.assert_array_equal(queue[sl, 2], yaw[sl])
    if queue[sl, 3:].any():
        raise ValueError("search translated or requested rest")
    return yaw


def motion(row, data, trace, *, log, mode, arm, ages, **options):
    source = original(trace, log, int(row["seed"]), ages, mode)
    yaw = requests(trace, arm) if row["arm"] == "spinhold" else None
    staged_audit.motion(row, data, trace, original=source, search_yaw=yaw, **options)
