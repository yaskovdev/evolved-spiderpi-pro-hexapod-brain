"""Exp448. Integrate the predicted number of posts over the union of the footprint samples."""
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from robot import body_query

METHODS = ("tube", "peak", "repeat", "coarse", "coverage")
X, Y = np.arange(-7, 58) / 20, np.arange(-24, 25) / 20
CENTRES = np.stack(np.meshgrid(X[:-1], Y[:-1], indexing="ij"), axis=-1).reshape(-1, 2) + .025
RADIUS = .305


def cells(sites):
    if not np.isfinite(sites).all():
        raise ValueError("invalid post position")
    i = np.searchsorted(X, sites[:, 0], side="right") - 1
    j = np.searchsorted(Y, sites[:, 1], side="right") - 1
    keep = (0 <= i) & (i < len(X) - 1) & (0 <= j) & (j < len(Y) - 1)
    return i[keep] * (len(Y) - 1) + j[keep]


def covered(points):
    if (not np.isfinite(points).all() or np.any(points - RADIUS < [X[0], Y[0]])
            or np.any(points + RADIUS >= [X[-1], Y[-1]])):
        raise ValueError("swept footprint outside the grid")


def actual(points, posts):
    covered(points)
    distances = cdist(points.reshape(-1, 2), posts).reshape(*points.shape[:2], len(posts))
    return (distances.min(axis=1) <= RADIUS).sum(axis=1)


@njit(cache=True)
def integral(points, centres, counts, blind):
    result = np.zeros((5, len(points)))
    for j, path in enumerate(points):
        used = np.zeros((len(centres), 5), np.bool_)
        for x, y in path:
            at_point = 0.
            for i, (u, v) in enumerate(centres):
                dx, dy = u - x, v - y
                if abs(dx) > RADIUS + .0125 or abs(dy) > RADIUS + .0125:
                    continue
                if not used[i, 4] and dx**2 + dy**2 <= RADIUS**2:
                    used[i, 4] = True
                    result[3, j] += counts[i]
                for k in range(4):
                    a = dx + (.0125 if k % 2 else -.0125)
                    b = dy + (.0125 if k >= 2 else -.0125)
                    if a*a + b*b <= RADIUS**2:
                        at_point += .25 * counts[i]
                        if not used[i, k]:
                            used[i, k] = True
                            result[0, j] += .25 * counts[i]
                            result[4, j] += .25 * blind[i]
            result[1, j] = max(result[1, j], at_point)
            result[2, j] += at_point
    return result


def choose(scores, lengths):
    if (scores.shape != (len(METHODS), len(body_query.ROUTES)) or lengths.shape != (len(body_query.ROUTES),)
            or not np.isfinite(scores).all() or not np.isfinite(lengths).all() or np.any(scores < 0.)):
        raise ValueError("invalid path estimates")
    return {m: body_query.ROUTES[np.lexsort((lengths, row))[0]]
            for m, row in zip(METHODS, np.round(scores, 10), strict=True)}


def evaluate(history, predictors):
    from robot import rank_routes

    scan = rank_routes.replay(history)
    points, lengths = body_query.queries(scan.distance[0])
    covered(points)
    features = body_query.site_features(history, scan, CENTRES)
    full, blind = [predict(features) for predict in predictors]
    for counts in (full, blind):
        if counts.shape != (len(CENTRES),) or not np.isfinite(counts).all() or (counts < 0.).any():
            raise ValueError("invalid cell predictions")
    scores = integral(points, CENTRES, full, blind)
    return scores, lengths, choose(scores, lengths)
