"""Exp329. Keep the routes until all explanations of the same readings have been compared."""
import numpy as np

from robot import path_correction, return_causes, visual_route
from spider import sonar_route

ARMS = ("default", "regret")


def select(costs):
    loss = (costs - costs[:, :1]).max(axis=0)
    regret = (costs - costs.min(axis=1, keepdims=True)).max(axis=0)
    return dict(default=int(loss.argmin()), regret=int(regret.argmin()))


class Scan(visual_route.Scan):
    def __init__(self, rule, speeds):
        super().__init__("memory", speeds)
        self.rule = rule
        self.table = None

    def choose(self, i, points):
        axis, distance = self.axis[i], self.distance[i]
        bend = super().choose(i, points)
        if not len(self.costs):
            return bend
        echoes = points[:, :2] @ path_correction.axes(self.axis[i] - axis)
        _, self.table = return_causes.table(np.asarray(self.buffer), np.asarray(self.walls), self.axis[i],
                                            self.distance[i], echoes, self.costs, centre=(axis, distance))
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
