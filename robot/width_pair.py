"""Exp336. Predict the change in outcome from halving a proposed sonar bend."""
import math

import numpy as np
from scipy.interpolate import RBFInterpolator

from robot import echo_clock, path_correction, return_causes, return_scan, route_menu, visual_route
from spider import forage2d

FEATURES = {"proposal": 4, "echo": 10, "pair": 22}


def nearest(sites, bend, distance):
    """One minimum per path segment, full bend followed by half bend."""
    lines = np.stack([echo_clock.path(b, distance) for b in (bend, bend / 2)])
    return segment_gaps(sites, lines).ravel()


def segment_gaps(sites, lines, *, sides=False, cap=.60):
    v = np.diff(lines, axis=1)
    delta = sites[:, None, None, :2] - lines[:, :-1]
    t = (delta * v).sum(axis=-1) / np.maximum(1e-12, (v * v).sum(axis=-1))
    gaps = np.linalg.norm(delta - np.clip(t, 0., 1.)[..., None] * v, axis=-1)
    if not sides:
        return gaps.min(axis=0, initial=cap)
    cross = v[..., 0] * delta[..., 1] - v[..., 1] * delta[..., 0]
    # A site on the line constrains both sides. No return is not a long range.
    eligible = np.stack((cross >= 0., cross <= 0.), axis=-1)
    nearest = np.where(eligible, gaps[..., None], cap).min(axis=0, initial=cap)
    return np.stack((nearest, eligible.any(axis=0)), axis=-1)


def features(bend, goal, centre, aim, points, samples, walls):
    axis, distance = aim
    x, y = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    proposal = [abs(bend), centre[1], x, np.sign(bend) * y]
    echoes = points[:, :2] @ path_correction.axes(axis - centre[0])
    poses = samples[return_scan.RATE - 1::return_scan.RATE, :3]
    omit = return_causes.compatible(walls, return_causes.edges(poses, *centre)).any(axis=0)
    full = visual_route.grid(samples, walls, axis, True)
    remaining = visual_route.grid(samples, np.where(omit, forage2d.WALL_REACH, walls), axis, True)
    return np.concatenate([proposal, *(nearest(sites, bend, distance) for sites in (echoes, full, remaining))])


class Predictor:
    def __init__(self, x, delta, method=None):
        self.size = x.shape[1] if method is None else FEATURES[method]
        train = x[:, :self.size]
        self.mean = train.mean(axis=0)
        self.scale = np.maximum(.05, train.std(axis=0))
        self.model = RBFInterpolator((train - self.mean) / self.scale, delta, smoothing=.2, degree=0,
                                     kernel="gaussian", epsilon=1 / math.sqrt(2 * self.size))

    def __call__(self, x):
        return self.model((x[:, :self.size] - self.mean) / self.scale)


def narrow(change):
    touch, _, clean = change
    return touch < 0. and clean > 0.


class Scan(route_menu.Scan):
    """Keep Residual's straight branch. Neither the fit nor the forecast sees the room."""
    def __init__(self, speeds, predictor=None):
        super().__init__("residual", speeds)
        self.predictor = predictor
        self.full = self.inputs = self.change = None

    def choose(self, i, points):
        centre = self.axis[i], self.distance[i]
        bend = super().choose(i, points)
        self.full = 0. if len(self.costs) else bend
        if not self.reduced:
            return bend
        self.full = 2 * bend
        self.inputs = features(self.full, self.goal, centre, (self.axis[i], self.distance[i]), points,
                               np.asarray(self.buffer), np.asarray(self.walls))
        if self.predictor is not None:
            self.change, = self.predictor(self.inputs[None])
            self.reduced = narrow(self.change)
        return bend if self.reduced else self.full
