"""Exp457. Rebuild the hypothetical views from delivered poses, sectors and requested yaw."""
import math

import numpy as np

from robot import echo_clock, staged_audit, target_search
from spider import forage2d, mat_slam, sonar_route, step_guard, world2d


def lens(centres, pos, yaw):
    rays = (centres - pos[:, None]) * np.exp(-1j * yaw[:, None]) - forage2d.CAMERA_X
    bearing = np.angle(rays)
    visible = ((abs(bearing) < forage2d.FIELD) & (rays.real >= forage2d.MAT_NEAR)
               & (abs(rays) < forage2d.REACH))
    return visible, bearing, abs(rays)


def reconstruct(mode, poses, walls, previous, start):
    """Recompute pair completion by comparing individual frames, not bearing extrema."""
    positions = poses[:, 0] + 1j * poses[:, 1]
    centres = positions[0] + (target_search.CENTRES @ [1., 1j]) * np.exp(1j * poses[0, 2])
    yaw = poses[:, 2]
    eligible, angles, ranges = lens(centres, positions - .2 * np.diff(positions, prepend=positions[0]),
                                    yaw - .2 * np.diff(yaw, prepend=yaw[0]))
    sectors = np.abs(angles[..., None] - forage2d.WALL_ANGLES).argmin(axis=2)
    masked = eligible & (ranges <= np.take_along_axis(walls, sectors, axis=1))
    past = np.stack((eligible, masked), axis=1)
    gap = math.radians(14.)
    expiry = int(mat_slam.EXPIRE)
    turns = np.radians([28., 14., 0., -14., -28.])
    a, b = np.repeat(turns, 5), np.tile(turns, 5)
    last = np.zeros_like(past[0], int)
    for i in range(len(poses)):
        def match(index, bearing):
            window = slice(max(0, index - expiry), i + int(index > i))
            return (past[window] & (abs(angles[window] - bearing) >= gap)[:, None]).any(axis=0)

        complete = past[i] if mode == "age" else past[i] & match(i, angles[i])
        last[complete] = i + 1
        if i < start:
            continue
        origin = yaw[i] + previous[i] * step_guard.TURN * world2d.DECIDE * .08
        fields, forecast, _ = lens(centres, np.full(30, positions[i]), origin + np.r_[.72 * turns, a + .72 * b])
        if mode == "age":
            covered = (fields[:5].repeat(5, axis=0) | fields[5:])[:, None]
        else:
            pairs = np.array([ok & match(i + 1 + int(j >= 5), angle)
                              for j, (ok, angle) in enumerate(zip(fields, forecast, strict=True))])
            together = (abs(forecast[:5].repeat(5, axis=0) - forecast[5:]) >= gap)
            together &= fields[:5].repeat(5, axis=0) & fields[5:]
            covered = pairs[:5].repeat(5, axis=0) | pairs[5:] | together[:, None]
        scores = np.where(covered, i + 2 - last, 0).sum(axis=(1, 2))
        yield scores.reshape(5, 5), sonar_route.turn(a[scores.argmax()])


def verify(row, data, trace, *, scans, **options):
    scan = scans[row["layout"], "spinhold"]
    views, queue = trace["views"], trace["queue"]
    d = trace["decision"][:len(views)]
    poses = trace["signal"][d[:, 0].astype(int) // echo_clock.EVERY, :3]
    turns = np.zeros(len(d))
    active = np.flatnonzero(views[:, 1:3].any(axis=1))
    start = None
    scores = []
    if len(active):
        first = active[0]
        turns[first:] = [0. if seen else sonar_route.turn(angle)
                         for seen, angle in zip(d[first:, 1], views[first:, 4], strict=True)]
        stop = next(iter(np.flatnonzero(d[:, 1])), len(d))
        full = np.flatnonzero(abs(poses[first:stop, 2] - poses[0, 2]) >= math.tau)
        if len(full):
            start = int(first + full[0])
            if scan.mode == "pause":
                turns[start:stop:2] = 0.
            else:
                previous = np.r_[0., queue[:stop - 1, 2]]
                forecasts = reconstruct(scan.mode, poses[:stop], d[:stop, 4:11], previous, start)
                for i, (values, turn) in enumerate(forecasts, start):
                    turns[i] = turn
                    scores.append(values)
            if scan.switch != start + 1:
                raise ValueError("incorrect blank sweep")
        np.testing.assert_array_equal(turns[first:], queue[first:len(d), 2])
        if queue[first:len(d), 3:].any():
            raise ValueError("translated or asked for rest during search")
    if start is None and scan.switch is not None:
        raise ValueError("unexpected change of search")
    np.testing.assert_array_equal(scores, scan.forecasts)
    staged_audit.motion(row, data, trace, search_yaw=turns, **options)


def fork(reference, trace):
    a, b = reference["queue"], trace["queue"]
    n = min(len(a), len(b))
    changes = np.flatnonzero((a[:n, 2:] != b[:n, 2:]).any(axis=1))
    moved = staged_audit.divergence(reference, trace)
    if not len(changes):
        if moved is not None or len(a) != len(b):
            raise ValueError("motion changed without a different request")
        return None, None
    i = int(changes[0])
    np.testing.assert_array_equal(a[:i + 1, :2], b[:i + 1, :2])
    for name in ("decision", "views", "detection", "error", "feedback"):
        np.testing.assert_array_equal(reference[name][:i + 1], trace[name][:i + 1])
    request, due = map(int, a[i, :2])
    if (trace["decision"][:i + 1, 1].any() or a[i, 3:].any() or b[i, 3:].any()
            or moved != (due if due < len(reference["action"]) else None)):
        raise ValueError("unexpected change before a blank or outside delivery")
    return request, moved
