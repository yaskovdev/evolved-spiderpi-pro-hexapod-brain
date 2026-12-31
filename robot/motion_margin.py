"""Exp373. Project the spread of a candidate body path onto each moving leg's clearance."""
import math

from numba import njit
import numpy as np

from robot import floor_post as post, leg_reach as reach

METHODS = ("fixed", "age", "xy", "normal")
FLOOR = .005


def error(measured, simulated):
    e = measured - simulated
    e[:, 2] = (e[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return e


def moment(walks):
    """Each walk supplies one second moment per tick, including systematic error."""
    return np.mean([np.mean(e[..., :, None] * e[..., None, :], axis=0) for e in walks], axis=0)


@njit(cache=True)
def scales(m, nx, ny, rx, ry):
    yaw = rx * ny - ry * nx
    age = .5 * (m[0, 0] + m[1, 1])
    xy = nx * nx * m[0, 0] + 2 * nx * ny * m[0, 1] + ny * ny * m[1, 1]
    normal = xy + yaw * (2 * nx * m[0, 2] + 2 * ny * m[1, 2] + yaw * m[2, 2])
    return math.sqrt(age + FLOOR**2), math.sqrt(xy + FLOOR**2), math.sqrt(normal + FLOOR**2)


@njit(cache=True)
def scores(segments, radii, centres, moments, sites):
    """Smallest multiplier that would close each gap. A further link can win after projection."""
    result = np.full((len(segments), len(sites), 4), np.inf)
    for t in range(len(segments)):
        for i in range(len(radii)):
            ax, ay = segments[t, i, 0]
            dx, dy = segments[t, i, 1, 0] - ax, segments[t, i, 1, 1] - ay
            length2 = dx * dx + dy * dy
            for j in range(len(sites)):
                x, y = sites[j, 0] - ax, sites[j, 1] - ay
                u = min(1., max(0., (x * dx + y * dy) / length2)) if length2 else 0.
                x, y = x - u * dx, y - u * dy
                d = math.sqrt(x * x + y * y)
                gap = d - radii[i] - reach.RADIUS
                if gap <= post.EPS:
                    result[t, j, :] = 0.
                    continue
                rx, ry = ax + u * dx - centres[t, 0], ay + u * dy - centres[t, 1]
                age, xy, normal = scales(moments[t], x / d, y / d, rx, ry)
                result[t, j, 0] = min(result[t, j, 0], gap * 1000)
                result[t, j, 1] = min(result[t, j, 1], gap / age)
                result[t, j, 2] = min(result[t, j, 2], gap / xy)
                result[t, j, 3] = min(result[t, j, 3], gap / normal)
    return result


def forecast(gait, path, moments, sites=post.SITES):
    links, radii = reach.links(gait)
    if moments.shape != (len(path), 3, 3) or len(links) != len(path):
        raise ValueError("inconsistent prediction horizon")
    result = scores(post.world(links, path), radii, path[:, :2], moments, sites)
    if not np.isfinite(result).all():
        raise ValueError("invalid gap or uncertainty")
    return result


def thresholds(positives, miss):
    """Upper tail of a mixture of walks, not a pool of independent sites. Warn on ties."""
    values = np.concatenate(positives)
    weights = np.concatenate([np.full(len(x), 1. / len(x)) for x in positives])
    order = values.argsort(axis=0)
    mass = weights[order].cumsum(axis=0) / len(positives)
    index = (mass < 1. - miss - 1e-12).sum(axis=0)
    cols = np.arange(values.shape[1])
    return values[order[index, cols], cols]
