"""Exp442. Score the same route on whole local scenes, not a cloud of possible reflectors."""
from functools import lru_cache
import math

import numpy as np
from numba import njit
from scipy.stats import qmc

from robot import early_routes, mat_shadow, path_correction, rank_routes, return_scan, swept_clearance, target_search
from spider import forage2d, landing, world2d

POST = .025
ROUTES = tuple(early_routes.PATHS)
METHODS = ("many", "single", "prior", "every", "ranges", "disc", "points")


@lru_cache(maxsize=1)
def samples():
    return qmc.Sobol(19, scramble=True, seed=442).random_base2(12)


def maps(distance):
    u = samples()
    n = (6 * u[:, 0]).astype(int)
    disc = distance * ([1., 0.] + (2 * u[:, 1:3] - 1.) * [.08, math.tan(math.radians(4.))])
    posts = u[:, 3:13].reshape(-1, 5, 2) * [distance + .4, 2.1] - [.2, 1.05]
    inside = ((np.square(posts).sum(axis=2) < (world2d.RADIUS + POST)**2)
              | (np.square(posts - disc[:, None]).sum(axis=2) < (landing.DISC + POST)**2))
    keep = ~np.any(inside & (np.arange(5) < n[:, None]), axis=1)
    # Interleave the reflections so that the smaller bank is a prefix of the larger one.
    centres = np.concatenate((posts, disc[:, None]), axis=1)[keep]
    xy = (centres[:, None] * np.array([[[1., 1.]], [[1., -1.]]])).reshape(-1, 6, 2)
    return xy, n[keep].repeat(2), (u[keep, 13:] < .5).repeat(2, axis=0), 2 * keep[:len(u) // 2].sum()


@njit(cache=True)
def sector(x, y, radius, c, s):
    """Nearest surface in a cone about +x. c and s are cosine and sine of its half angle."""
    d2 = x * x + y * y
    if d2 <= radius * radius:
        return 0.
    y = abs(y)
    outside = c * y - s * x
    if outside <= 0.:
        return math.sqrt(d2) - radius
    along = c * x + s * y
    if along <= 0. or outside > radius:
        return np.inf
    return along - math.sqrt(radius * radius - outside * outside)


@njit(cache=True)
def compatibility(observed, predicted, near):
    camera = near > 0.
    limit = 1.5 if camera else 1.
    if 0. < observed < limit:
        if predicted >= limit:
            return .35 if camera else .10
        depth = max(near, predicted)
        z = (observed - depth) / (.03 + .18 * depth)
        return .2 + .8 * math.exp(-.5 * z * z)
    if predicted < limit:
        return .35 if camera else .80
    return 1.


def poses(reports, axis, offset):
    yaw = reports[:, 2] - axis
    direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
    origin = (reports[:, :2] - reports[-1, :2]) @ path_correction.axes(axis)
    return origin + offset * direction, yaw


def rays(reports, walls, seen, axis):
    lens, heading = poses(reports, axis, forage2d.CAMERA_X)
    camera = slice(return_scan.RATE - 1, None, return_scan.RATE)
    lens, heading = lens[camera], heading[camera]
    disc = np.column_stack((lens, np.cos(heading), np.sin(heading), seen, mat_shadow.group_weights(lens, heading)))
    echo = reports[-return_scan.BLOCK:]
    sound, yaw = poses(echo, axis, world2d.SONAR_X)
    beams = []

    def add(xy, angles, low, high, near, values):
        mid, half = angles + (low + high) / 2, (high - low) / 2
        beams.extend((x, y, math.cos(a), math.sin(a), math.cos(half), math.sin(half), near, v, w)
                     for (x, y), a, v, w in zip(xy, mid, values, mat_shadow.group_weights(xy, angles), strict=True))

    angle = world2d.SONAR_RAYS[-1]
    add(sound, yaw, -angle, angle, 0., echo[:, 3])
    angles = forage2d.WALL_ANGLES
    edges = np.r_[-forage2d.FIELD, (angles[1:] + angles[:-1]) / 2, forage2d.FIELD]
    k = len(return_scan.LOOKS)
    for j, near in enumerate(forage2d.WALL_NEAR):
        add(lens[-k:], heading[-k:], edges[j], edges[j + 1], near, walls[-k:, j])
    return np.asarray(beams), disc


@njit(cache=True)
def visible(scene, n, x, y, c, s):
    dx, dy = scene[-1, 0] - x, scene[-1, 1] - y
    along = c * dx + s * dy
    d2 = dx * dx + dy * dy
    if (along < forage2d.MAT_NEAR or d2 >= forage2d.REACH**2
            or along <= math.cos(forage2d.FIELD) * math.sqrt(d2)):
        return False
    for j in range(n):
        u, v = scene[j, 0] - x, scene[j, 1] - y
        t = min(1., max(0., (dx * u + dy * v) / d2))
        if (u - t * dx)**2 + (v - t * dy)**2 < POST**2:
            return False
    return True


@njit(cache=True)
def predict(scene, n, reflects, x, y, c, s, ca, sa, near):
    depth = np.inf
    for j in range(n + 1):
        if j == n:
            if not near or not reflects[-1]:
                break
            k, radius = -1, landing.DISC
        else:
            if near and not reflects[j]:
                continue
            k, radius = j, POST
        u, v = scene[k, 0] - x, scene[k, 1] - y
        depth = min(depth, sector(u * c + v * s, v * c - u * s, radius, ca, sa))
    return depth


@njit(cache=True)
def evaluate(scenes, counts, reflects, beams, reports, lines):
    evidence = np.empty((len(scenes), 3))
    clear = np.empty((len(scenes), len(lines)))
    for i in range(len(scenes)):
        scene, n = scenes[i], counts[i]
        ranges = disc = every = 0.
        for x, y, c, s, ca, sa, near, measured, weight in beams:
            depth = predict(scene, n, reflects[i], x, y, c, s, ca, sa, near)
            score = math.log(compatibility(measured, depth, near))
            ranges += weight * score
            every += score
        for x, y, c, s, seen, weight in reports:
            p = target_search.DETECT if visible(scene, n, x, y, c, s) else .05
            score = math.log(p if seen else 1. - p)
            disc += weight * score
            every += score
        evidence[i] = ranges, disc, every
        for j, line in enumerate(lines):
            clear[i, j] = swept_clearance.line_gap(scene[:n], line) > POST
    return evidence, clear


def summarize(evidence, clear, gaps, lengths):
    ranges, disc, every = evidence.T
    both = ranges + disc
    logs = np.stack((both, both, np.zeros_like(both), every, ranges, disc))
    weights = np.exp(logs - logs.max(axis=1, keepdims=True))
    weights[1] = 0.
    weights[1, both.argmax()] = 1.
    weights /= weights.sum(axis=1, keepdims=True)
    scores = np.round(np.vstack((weights @ clear, gaps)), 10)
    if np.isnan(scores).any():
        raise ValueError("invalid map score")
    choices = [ROUTES[max(range(len(row)), key=lambda j: (row[j], -lengths[j]))] for row in scores]
    return scores, choices, 1. / np.square(weights).sum(axis=1)


def decide(reports, walls, seen, axis, distance, aim, reach):
    if (reports.shape != (len(seen) * return_scan.RATE + 1, 4) or len(seen) < len(return_scan.LOOKS)
            or walls.shape != (len(seen), forage2d.WALL_RAYS) or not np.isin(seen, (0, 1)).all()
            or not np.isfinite(reports).all() or not np.isfinite(walls).all()
            or not np.isfinite((distance, axis, aim, reach)).all() or min(distance, reach) <= 0.):
        raise ValueError("incomplete sweep or goal")
    # The landmark can be off the chosen aim. Keep the scene in the unshifted landmark frame.
    rotation = path_correction.axes(aim - axis)
    lines = np.stack([swept_clearance.line(reach, *v, rotation) for v in early_routes.PATHS.values()])
    lengths = np.array([math.hypot(reach / 4, a) + math.hypot(reach / 2, b - a) + math.hypot(reach / 4, b)
                        for a, b in early_routes.PATHS.values()])
    points = swept_clearance.endpoints(reports, walls) @ path_correction.axes(reports[-1, 2] - axis).T
    gaps = np.array([swept_clearance.line_gap(points, line) for line in lines])
    scenes, counts, reflects, half = maps(distance)
    evidence, clear = evaluate(scenes, counts, reflects, *rays(reports, walls, seen, axis), lines)
    return [summarize(evidence[:n], clear[:n], gaps, lengths) for n in (len(scenes), half)]


def replay(prefix):
    reports, views, _ = prefix
    scan = rank_routes.replay(prefix)
    x, y = views[-1, 11:13]
    axis = reports[-1, 2] + math.atan2(y, x)
    return decide(reports, views[:, 4:11], views[:, 1], axis, math.hypot(x, y), scan.axis[0], scan.distance[0])
