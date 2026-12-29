"""A local hybrid update for anonymous mats (exp271). The continuous prior is MatSlam's joint EKF.

The discrete variable chooses an old mark or an independent new place. The latter also covers a moved disc:
one new sighting cannot say whether to remove the old one. Sum over pose errors before comparing matches,
not just over their best fits. The scene scores and birth rate are assumptions to test, not calibrated odds.
"""
from collections import deque
import math
from typing import NamedTuple

import gtsam
import numpy as np

from spider import mat_slam, world2d

OLD_PRIOR = 0.8
BIRTH_AREA = 16.0
ACCEPT = 0.9
SUPPORT = math.log(3)
WINDOW = 20.0
ECHO_SD = 0.22
SECTOR = math.tau / 12
CLOSE = 0.40


class Mode(NamedTuple):
    mark: int | None
    weight: float
    position: np.ndarray
    covariance: np.ndarray
    point: np.ndarray
    support: float
    pairs: int


def alternatives(mean, p, w, perp, r, candidates):
    """Modes at this look. Each candidate is (mark, sonar log odds against no correction, paired directions).

    Work in whitened coordinates of the active state. The start position can be exact and the step scale
    disabled, so the prior need not be invertible. The EKF applies the selected observation to the full state.
    """
    indices = [0, 1, 2]
    for k, _, _ in candidates:
        m = mat_slam.BASE + 2 * k
        indices.extend((m, m + 1))
    values, axes = np.linalg.eigh(p[np.ix_(indices, indices)])
    root = axes * np.sqrt(np.maximum(values, 0.0))
    n = len(indices)
    graph = gtsam.HybridGaussianFactorGraph()
    graph.push_back(gtsam.JacobianFactor(0, np.eye(n), np.zeros(n), gtsam.noiseModel.Unit.Create(n)))
    noise = gtsam.noiseModel.Unit.Create(2)
    chol = np.linalg.cholesky(r)
    norm = math.log(2 * math.pi * np.prod(np.diag(chol)))
    factors = []
    for i, (k, support, _) in enumerate(candidates):
        j = 3 + 2 * i
        h = root[j:j + 2] - root[:2] - np.outer(perp, root[2])
        innovation = w - (mean[indices[j:j + 2]] - mean[:2])
        a, b = np.linalg.solve(chol, h), np.linalg.solve(chol, innovation)
        factors.append((gtsam.JacobianFactor(0, a, b, noise), norm - math.log(OLD_PRIOR / len(candidates)) - support))
    # A new place gives no information on the pose. Its density, like that of a return, is per square metre.
    birth = gtsam.JacobianFactor(0, np.zeros((2, n)), np.zeros(2), noise)
    factors.append((birth, math.log(BIRTH_AREA / (1 - OLD_PRIOR))))
    graph.push_back(gtsam.HybridGaussianFactor((1, len(factors)), factors))
    net = graph.eliminateSequential(gtsam.Ordering([0, 1]))
    marginal = net.discreteMarginal()
    choice = gtsam.DiscreteValues()
    modes = []
    for i, (k, support, pairs) in enumerate([*candidates, (None, 0., 0)]):
        choice[1] = i
        correction = root @ net.optimize(choice).at(0)
        upper, _ = net.choose(choice).matrix()
        xy = np.linalg.solve(upper.T, root[:2].T)
        j = 3 + 2 * i
        point = mean[:2] + w if k is None else mean[indices[j:j + 2]] + correction[j:j + 2]
        modes.append(Mode(k, marginal.evaluate(choice), mean[:2] + correction[:2], xy.T @ xy, point, support, pairs))
    return tuple(modes)


class Echo(NamedTuple):
    time: float
    origin: np.ndarray
    angle: float
    distance: float


def scene(history, now, odom, mean):
    """Project a short odometry segment into the current corrected frame, not through past map jumps."""
    angle, scale = mean[2], 1 + mean[3]
    c, s = math.cos(angle), math.sin(angle)
    rotation = scale * np.array([[c, -s], [s, c]])
    return [Echo(e.time, mean[:2] + rotation @ (e.origin - odom), e.angle + angle, e.distance)
            for e in history if now - e.time <= WINDOW]


def verify(reference, current, mark, shift):
    """Does translating the robot by shift line up the echoes better than leaving it alone?

    The reference is relative to the saved mark. Compare projected endpoints from roughly parallel beams
    at nearby viewpoints under at least one hypothesis. A direction can vote once, not once a second.
    Bound the contribution of each sector: a chair need not have stayed there.
    """
    if not reference or not current:
        return 0., 0
    pairs = {}
    for e in current:
        if e.time <= reference[-1].time:
            continue
        sector = round(e.angle / SECTOR) % 12
        for old in reference:
            gap = math.remainder(e.angle - old.angle, math.tau)
            if abs(gap) > world2d.SONAR_RAYS[-1] or round(old.angle / SECTOR) % 12 != sector:
                continue
            delta = e.origin - (mark + old.origin)
            near = min(np.linalg.norm(delta), np.linalg.norm(delta + shift))
            if near > 0.65:
                continue
            cost = abs(gap) + 0.1 * near
            if sector in pairs and pairs[sector][0] < cost:
                continue
            a = e.angle - gap / 2
            u = np.array([math.cos(a), math.sin(a)])
            d = delta @ u + (e.distance - old.distance) * math.cos(gap / 2)
            loss = min((d / ECHO_SD) ** 2, 9.)
            shifted = min(((d + shift @ u) / ECHO_SD) ** 2, 9.)
            pairs[sector] = cost, (loss - shifted) / 2
    if len(pairs) < 3:
        return 0., len(pairs)
    return sum(vote for _, vote in pairs.values()), len(pairs)


class MatBelief:
    """Per-robot sonar segments and local association posteriors. No world or driver identities."""

    def __init__(self, n, limit):
        self.history = [deque(maxlen=24) for _ in range(n)]
        self.references = [[[] for _ in range(limit)] for _ in range(n)]
        self.pending = [[() for _ in range(mat_slam.TENTATIVE)] for _ in range(n)]
        self.used = np.zeros((n, limit), bool)
        self.modes = {}

    def begin(self, slam, heading, ranges, fresh):
        self.used.fill(False)
        self.modes = {}
        if ranges is not None:
            for q, d in enumerate(ranges):
                if (fresh is None or fresh[q]) and 0.02 < d < world2d.SONAR_MAX - 0.1:
                    self.history[q].append(Echo(slam.now, slam.last[q].copy(), heading[q], d))

    def remember(self, slam, q, k):
        self.used[q, k] = True
        echoes = scene(self.history[q], slam.now, slam.last[q], slam.mean[q])
        if echoes:
            mark = slam.mark(q, k)
            self.references[q][k] = [e._replace(origin=e.origin - mark) for e in echoes]

    def associate(self, slam, key, q, w, perp, r):
        mean, p = slam.mean[q], slam.p[q]
        point = mean[:2] + w
        compatible, close = [], []
        for k in np.flatnonzero(slam.known[q]):
            near = np.linalg.norm(slam.mark(q, k) - point) <= min(slam.merge, CLOSE)
            if self.used[q, k]:
                if near:
                    return -1
                continue
            if mat_slam._update(mean, p, k, w, perp, r, False) <= mat_slam.GATE:
                compatible.append(k)
                if near:
                    close.append(k)
        if len(close) == 1:
            for j, modes in enumerate(self.pending[q]):
                if modes and np.linalg.norm(slam.first[q, j] - point) <= slam.merge:
                    slam.count[q, j] = 0
            return close[0]

        j = mat_slam._candidate(slam.first, slam.count, slam.seen_last, slam.call, q, *point, slam.now,
                                slam.merge, mat_slam.EXPIRE)
        if slam.call[q, j] == slam.decision:
            return -1
        slam.call[q, j] = slam.decision
        slam.seen_last[q, j] = slam.now
        slam.count[q, j] += 1
        self.pending[q][j] = ()
        if compatible:
            current = scene(self.history[q], slam.now, slam.last[q], mean)
            candidates = []
            for k in compatible:
                mark = slam.mark(q, k)
                support, pairs = verify(self.references[q][k], current, mark, mark - point)
                candidates.append((int(k), support, pairs))
            # Replace, do not multiply, posteriors from overlapping windows. The single-mode EKF has
            # not consumed any of these tentative sightings. Only the deciding look enters it, once.
            modes = alternatives(mean, p, w, perp, r, candidates)
            self.modes[key, q] = self.pending[q][j] = modes
            best = max(modes, key=lambda mode: mode.weight)
            if slam.count[q, j] < max(2, slam.confirm) or best.weight < ACCEPT:
                return -1
            if best.mark is not None:
                if best.support < SUPPORT:
                    return -1
                slam.count[q, j] = 0
                return best.mark
        if slam.count[q, j] >= slam.confirm:
            free = np.flatnonzero(~slam.known[q])
            if len(free):
                slam.count[q, j] = 0
                return free[0]
        return -1
