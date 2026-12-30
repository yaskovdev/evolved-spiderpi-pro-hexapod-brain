"""Exp329. Keep the routes until all explanations of the same readings have been compared."""
import numpy as np

from robot import path_correction, return_causes, visual_route
from spider import sonar_route

ARMS = ("default", "regret")
CHECKS = ("full", "core", "residual")


def select(costs):
    loss = (costs - costs[:, :1]).max(axis=0)
    regret = (costs - costs.min(axis=1, keepdims=True)).max(axis=0)
    return dict(default=int(loss.argmin()), regret=int(regret.argmin()))


def supported(costs, residual):
    """Exp331. Compare the same two routes, never optimise a route on the union mask."""
    first = int(costs[0].argmin())
    spread = first if np.all(costs[:, first] < costs[:, 0]) else 0
    regret = select(costs)["regret"]
    checks = np.stack((costs[0], costs[1], residual))
    delta = checks[:, regret] - checks[:, spread]
    choices = {k: regret if d < 0 else spread for k, d in zip(CHECKS, delta, strict=True)}
    return choices, delta


class Scan(visual_route.Scan):
    def __init__(self, rule, speeds):
        super().__init__("memory", speeds)
        self.rule = rule
        self.table = self.omit = self.residual = self.choices = self.delta = None

    def choose(self, i, points):
        axis, distance = self.axis[i], self.distance[i]
        bend = super().choose(i, points)
        if not len(self.costs):
            return bend
        echoes = points[:, :2] @ path_correction.axes(self.axis[i] - axis)
        samples, walls = np.asarray(self.buffer), np.asarray(self.walls)
        self.omit, self.table = return_causes.table(samples, walls, self.axis[i], self.distance[i], echoes,
                                                    self.costs, centre=(axis, distance))
        if self.rule in CHECKS:
            union = self.omit.any(axis=0, keepdims=True)
            self.residual, = return_causes.alternatives(samples, walls, union, self.axis[i], self.distance[i],
                                                        echoes, None, self.costs)
            self.choices, self.delta = supported(self.table, self.residual)
            return sonar_route.OFFSETS[self.choices[self.rule]]
        return sonar_route.OFFSETS[select(self.table)[self.rule]]


class Fixed(visual_route.Scan):
    """For scoring alternatives only. Keep Simple's choice of endpoint."""
    def __init__(self, index, speeds):
        super().__init__("memory", speeds)
        self.index = index

    def choose(self, i, points):
        super().choose(i, points)
        if not len(self.costs):
            raise ValueError("cannot substitute a non-straight route")
        return sonar_route.OFFSETS[self.index]
