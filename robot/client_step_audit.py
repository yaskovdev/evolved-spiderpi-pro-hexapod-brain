"""Exp458. Recover each veto, order and release from the one-Hz client record."""
import math

import numpy as np

from robot import blank_turn, echo_clock, recheck_search, staged_audit
from spider import sonar_route, step_guard


def choice(samples, walls, previous, start):
    angles = samples[:, 2].copy()
    angles[1:] = .8 * angles[1:] + .2 * angles[:-1]
    checks = []
    for i in range(start, min(len(samples), start + recheck_search.CHECKS + 1)):
        view = samples[:i + 1, :2], angles[:i + 1], walls[:i + 1]
        gaps, _ = blank_turn.allowed(samples[:i + 1], view, previous[i])
        checks.append((i, gaps))
        if gaps:
            return checks, i, max(gaps, key=gaps.get)
        if abs(samples[i, 2] - samples[start, 2]) >= math.pi / 2:
            break
    return checks, None, None


def verify(row, data, trace, *, scans, **options):
    scan = scans[row["layout"], "spinhold"]
    views, queue = trace["views"], trace["queue"]
    d = trace["decision"][:len(views)]
    samples = trace["signal"][d[:, 0].astype(int) // echo_clock.EVERY, :4]
    active = np.flatnonzero(views[:, 1:3].any(axis=1))
    yaw, side = np.zeros(len(d)), np.zeros(len(d))
    checks, begin, direction = [], None, None
    if len(active):
        first = active[0]
        yaw[first:] = [0. if seen else sonar_route.turn(angle)
                       for seen, angle in zip(d[first:, 1], views[first:, 4], strict=True)]
        stop = next(iter(np.flatnonzero(d[:, 1])), len(d))
        blank = np.flatnonzero(abs(samples[first:stop, 2] - samples[0, 2]) >= math.tau)
        if len(blank):
            prior = np.vstack((np.zeros(3), queue[:-1, 2:5]))
            checks, begin, direction = choice(samples[:stop], d[:stop, 4:11], prior, first + blank[0])
        if begin is not None:
            end = min(begin + 2, stop)
            if scan.mode == "step":
                if end == begin + 2:
                    arcs = sonar_route.arcs(samples[:end], *samples[end - 1, :3])
                    if step_guard.clearance(arcs, prior[end - 1], 0., 0., .5 * direction) == -np.inf:
                        end -= 1
                side[begin:end] = .5 * direction
            yaw[begin:end] = 0.
        np.testing.assert_array_equal(queue[first:len(d), 2], yaw[first:])
        np.testing.assert_array_equal(queue[first:len(d), 3], 0.)
        np.testing.assert_array_equal(queue[:len(d), 4], side)
    if (checks, begin, direction) != (scan.checks, scan.choice, scan.side):
        raise ValueError("different search opportunity or lateral clearance")
    staged_audit.motion(row, data, trace, search_yaw=yaw, search_side=side, **options)


def fork(original, trace, scan):
    q, actual = original["queue"], trace["queue"]
    tick = staged_audit.divergence(original, trace)
    i = scan.choice
    if i is None:
        if tick is not None:
            raise ValueError("movement after veto")
        return None
    np.testing.assert_array_equal(q[:i], actual[:i])
    np.testing.assert_array_equal(q[i, :2], actual[i, :2])
    for name in ("decision", "detection", "error", "views", "feedback"):
        np.testing.assert_array_equal(original[name][:i + 1], trace[name][:i + 1])
    if tick != (q[i, 1] if q[i, 1] < len(original["action"]) else None) or trace["decision"][:i + 1, 1].any():
        raise ValueError("motion did not change at delivery of the first blind order")
    return tick
