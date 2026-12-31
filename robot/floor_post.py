"""Exp372. Compare moving legs and paths in a common frame at the start of a one-second block."""
import numpy as np

from robot import envelope_route, joint_travel, leg_reach as reach, motion_replay

SITES = (reach.NORMALS[::2, None, :] * np.arange(18, 56)[None, :, None] / 100).reshape(-1, 2)
SHIFTS = motion_replay.SHIFTS
SCALES = (1., 1. - .16 / 1.8)
BUFFER = .020
EPS = 1e-12


def relative(poses):
    local = motion_replay.local(poses)
    local[:, 2] = np.radians(local[:, 2])
    return local


def windows(track, blocks, *, first=1, seconds=1):
    """Return the same windows for every alignment, never filling a missing span with a held pose."""
    if len(track) < 2:
        return
    t, x, y, heading = track.T
    if not np.isfinite(track).all() or not np.all(np.diff(t) > 0.):
        raise ValueError("unusable phone clock")
    heading = np.unwrap(heading, period=360.)
    for block in range(blocks):
        ticks = block * reach.HZ + np.arange(first, seconds * reach.HZ + 1)
        times = ticks / reach.HZ + np.array(SHIFTS)[:, None]
        if times.min() < t[0] or times.max() > t[-1]:
            continue
        j = np.searchsorted(t, times)
        gaps = np.where(t[j] == times, 0., t[j] - t[j - 1])
        if gaps.max() <= .251:
            poses = np.stack([np.interp(times, t, v) for v in (x, y, heading)], axis=-1)
            yield block, gaps.max(), np.array([relative(p) for p in poses])


def world(segments, poses):
    axes = joint_travel.rotation(poses[:, 2])
    return segments @ axes[:, None].swapaxes(-1, -2) + poses[:, None, None, :2]


def gaps(shape, poses):
    segments, radii = shape
    return reach.distances(world(segments, poses), radii, SITES) - reach.RADIUS


def parts(boxes, poses):
    points = (SITES - poses[:, None, :2]) @ joint_travel.rotation(poses[:, 2])
    distances = envelope_route.rectangle(points.reshape(-1, 2), boxes).min(axis=1)
    return distances.reshape(len(poses), len(SITES)) - reach.RADIUS


def paths(gait, phone):
    return dict(gait=gait, legs=phone, xy=np.column_stack((phone[:, :2], gait[:, 2])),
                yaw=np.column_stack((gait[:, :2], phone[:, 2])))
