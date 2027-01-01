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


def switch(track, arm):
    """First qualifying unconfirmed view, reconstructed without the search state."""
    views = track["views"]
    attempts = np.flatnonzero(views[:, 1:3].any(axis=1))
    if not len(attempts):
        return None
    start = attempts[0]
    if arm in ("pause", "glide"):
        return start
    ticks = track["decision"][:len(views), 0].astype(int)
    if arm == "clock":
        active = ticks >= ticks[start] + 13 * echo_clock.HZ
    elif arm in ("sweep", "ease"):
        headings = track["signal"][ticks // echo_clock.EVERY, 2]
        active = np.abs(headings - headings[start]) >= 2 * np.pi
    else:
        return None
    candidates = np.flatnonzero(active[start:])
    return start + candidates[0] if len(candidates) else None


def requests(track, arm):
    views, queue = track["views"], track["queue"]
    active = np.flatnonzero(views[:, 1:3].any(axis=1))
    yaw = np.zeros(len(views))
    if not len(active):
        return yaw
    first = active[0]
    onset = switch(track, arm)
    for i in range(first, len(views)):
        slow = onset is not None and i >= onset
        pause = slow and arm in ("pause", "sweep", "clock") and i > first and queue[i - 1, 2] != 0.
        hold = track["decision"][i, 1] or pause
        if not hold:
            yaw[i] = sonar_route.turn(views[i, 4]) / (2 if slow and arm in ("glide", "ease") else 1)
    sl = slice(first, len(views))
    np.testing.assert_array_equal(queue[sl, 2], yaw[sl])
    if queue[sl, 3:].any():
        raise ValueError("search translated or requested rest")
    return yaw


def changed_request(original, trace, switched, first_move):
    left, right = original["queue"], trace["queue"]
    n = min(len(left), len(right))
    different = np.flatnonzero((left[:n] != right[:n]).any(axis=1))
    if not len(different):
        if len(left) != len(right) or first_move is not None:
            raise ValueError("motion changed before a different request")
        return None
    i = different[0]
    first, due = right[i, :2].astype(int)
    if switched is None or first < switched or not np.array_equal(left[i, :2], right[i, :2]):
        raise ValueError("request changed before switch or timing changed")
    if not np.array_equal(left[i, 3:], right[i, 3:]) or right[i, 5]:
        raise ValueError("first change must be search yaw only")
    np.testing.assert_array_equal(original["exposure"][:i + 1], trace["exposure"][:i + 1])
    if first_move != (due if due < len(trace["action"]) else None):
        raise ValueError("physical change did not follow delivery")
    return int(first)


def motion(row, data, trace, *, log, mode, arm, ages, **options):
    source = original(trace, log, int(row["seed"]), ages, mode)
    yaw = requests(trace, arm) if row["arm"] == "spinhold" else None
    staged_audit.motion(row, data, trace, original=source, search_yaw=yaw, **options)
