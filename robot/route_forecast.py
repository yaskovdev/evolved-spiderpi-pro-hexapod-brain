"""Exp320. Predict the joint event (furniture touch, requested belly load) for either bend."""
from collections import deque
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from robot import return_scan
from spider import forage2d, world2d

METHODS = ("proposal", "now", "history")
FIXED = ("region", "half")
LIMIT = 1.5
EDGES = np.radians(np.arange(-70., 71., 20.))


def pool(bearings, ranges, reach):
    """Nearest return and presence in each bin, not a free-space vote for missing ranges."""
    index = np.searchsorted(EDGES, bearings, side="right") - 1
    n = len(EDGES) - 1
    good = (ranges > 0.) & (ranges < reach) & (index >= 0) & (index < n)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, index[good], ranges[good])
    return np.r_[np.minimum(nearest, LIMIT), np.isfinite(nearest)]


def inputs(bend, goal, distance, axis, samples, walls):
    """All headings are onboard gyro estimates. The axis points to the unshifted filtered disc."""
    sign = 1. if bend > 0. else -1.
    x, y = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    proposal = np.array([abs(bend), distance, x, sign * y])
    heading = (samples[:, 2] - axis + np.pi) % math.tau - np.pi
    echo = samples[:, 3]
    current = walls[-1] if sign > 0. else walls[-1, ::-1]
    now = np.r_[proposal, sign * heading[-1], min(LIMIT, echo[-1]), 0. < echo[-1] < world2d.SONAR_MAX,
                np.minimum(current, LIMIT)]
    angles = heading[return_scan.RATE - 1::return_scan.RATE, None] + forage2d.WALL_ANGLES
    history = np.r_[now, pool(sign * heading, echo, world2d.SONAR_MAX),
                    pool(sign * angles, walls, forage2d.WALL_REACH)]
    return dict(proposal=proposal, now=now, history=history)


def features_at_departure(actions, signals, decisions, bend, goal):
    from robot.bend_report import history

    reports, views = history(actions, signals, decisions)
    tx, ty = views[-1, 11:13]
    axis = reports[-1, 2] + math.atan2(ty, tx)
    return inputs(bend, goal, math.hypot(tx, ty), axis, reports[-return_scan.BLOCK:],
                  views[-len(return_scan.LOOKS):, 4:11])


def training(directory):
    from robot import bend_report, guard_report

    groups = bend_report.index(guard_report.read(directory / "returns.tsv"))
    rows, features, labels = [], [], []
    for (condition, layout, seed), group in groups.items():
        ref = group["region"]
        bend = float(ref["bend"] or 0.)
        if condition != "ordinary" or layout not in ("chair", "wall", "slot") or not bend:
            continue
        with np.load(directory / f"ordinary-{layout}-{seed}.npz") as z:
            x = features_at_departure(z["region_action"], z["region_signal"], z["region_decision"],
                                      bend, int(ref["goal"]))
        rows.append(f"{layout}-{seed}")
        features.append(x)
        labels.append([2 * int(group[a]["touch"]) + int(group[a]["hit"]) for a in FIXED])
    if len(rows) != 114:
        raise ValueError("unexpected training set")
    return dict(keys=np.array(rows), events=np.array(labels),
                **{k: np.array([x[k] for x in features]) for k in METHODS})


def fit(x, events):
    """Fit both multinomial regressions together. Class index = 2 * touch + hit."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    y = np.eye(4)[events]

    def objective(flat):
        w = flat.reshape(design.shape[1], 8)
        logp = log_softmax((design @ w).reshape(y.shape), axis=-1)
        loss = -(y * logp).sum() + 5. * np.sum(w[1:] ** 2)
        grad = design.T @ (np.exp(logp) - y).reshape(len(x), 8)
        grad[1:] += 10. * w[1:]
        return loss, grad.ravel()

    result = minimize(objective, np.zeros(design.shape[1] * 8), jac=True, method="L-BFGS-B",
                      options=dict(ftol=1e-12, maxiter=1000))
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.reshape(design.shape[1], 8)
    w[1:] /= scale[:, None]
    w[0] -= mean @ w[1:]
    return w


def predict(weights, features):
    p = softmax((np.r_[1., features] @ weights).reshape(2, 4), axis=1)
    return np.column_stack((p[:, 2] + p[:, 3], p[:, 1] + p[:, 3], p[:, 1]))


def narrow(forecast):
    touch, hit, clean = forecast[1] - forecast[0]
    return bool(touch < 0. and hit >= 0. and clean > 0.)


class Selector(return_scan.Scan):
    def __init__(self, speeds, method, weights):
        super().__init__("region", speeds)
        self.method, self.weights = method, weights
        self.walls = deque(maxlen=len(return_scan.LOOKS))
        self.reduced = False
        self.features = self.prediction = None

    def decide(self, o, teacher, previous, proposed):
        self.walls.append(o["walls"][0].copy())
        return super().decide(o, teacher, previous, proposed)

    def choose(self, i, points):
        distance, axis = self.distance[i], self.axis[i]
        bend = super().choose(i, points)
        if bend == 0.:
            return bend
        if self.method == "simple":
            self.reduced = abs(bend) >= .24
        else:
            self.features = inputs(bend, self.goal, distance, axis, np.array(self.buffer),
                                   np.array(self.walls))[self.method]
            self.prediction = predict(self.weights, self.features)
            self.reduced = narrow(self.prediction)
        return .5 * bend if self.reduced else bend
