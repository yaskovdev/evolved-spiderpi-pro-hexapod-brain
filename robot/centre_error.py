"""Exp343. Numerical camera error conditional on earlier views, separate from the raw detection process."""
import math

import numpy as np
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist

from spider import forage2d

MODELS = ("fresh", "nearby", "fixed")
SCALES = np.array([math.radians(28.), .30])
ANGLE, RANGE = math.radians(4.), .08


def anchor(room, first):
    if first is None or not first["seen"][0]:
        return None
    yaw = room.initial[0]
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = room.initial_disc @ np.array([[c, -s], [s, c]])
    x -= forage2d.CAMERA_X
    a, d = math.atan2(y, x), math.hypot(x, y)
    error = (math.remainder(first["bearing"][0] - a, math.tau) / ANGLE, (first["distance"][0] / d - 1.) / RANGE)
    return (a, d), error


def factor(points, model):
    n = len(points)
    if model == "fixed":
        cov = np.full((n, n), .9)
    elif model == "nearby":
        sites = np.asarray(points) / SCALES
        cov = .9 * np.exp(-.5 * cdist(sites, sites, metric="sqeuclidean"))
    else:
        raise ValueError(model)
    np.fill_diagonal(cov, 1.)
    return cholesky(cov, lower=True)


class Report:
    def __init__(self, room, first, *, model):
        if model not in MODELS or forage2d.MAT_NOISE != (4., .08):
            raise ValueError("unexpected measurement model")
        self.model = model
        self.points, self.innovations, self.log = [], [], []
        initial = anchor(room, first)
        if initial is not None:
            point, error = initial
            self.points.append(point)
            self.innovations.append(error)

    def __call__(self, view, rng):
        seen, angle, distance, which = view
        if seen.shape != (1,):
            raise ValueError("expected a single observer")
        error = rng.normal(size=(2, 1))[:, 0]
        if seen[0] and self.model != "fresh":
            self.points.append((angle[0], distance[0]))
            self.innovations.append(error)
            # The first Cholesky row is [1]. Substituting the measured first residual conditions the rest.
            error = factor(self.points, self.model)[-1] @ self.innovations
        self.log.append(error)
        return (seen, angle + ANGLE * error[0] * seen,
                np.maximum(distance * (1. + RANGE * error[1] * seen), 0.), which)
