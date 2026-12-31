"""Exp395. Choose a turn by the chance of obtaining two usable reports, not a single raw detection."""
import math

import numpy as np
from scipy.special import softmax

from robot import four_post_trial, route_menu, target_search
from spider import mat_slam, step_guard, world2d

METHODS = ("fresh", "repeat")
SPAN = math.radians(30.)


class Belief:
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        self.copy = .8 if method == "repeat" else 0.
        self.log_weight = np.zeros(len(target_search.CENTRES))
        self.history = []
        self.recent = -np.inf
        self.yaw = self.previous_turn = 0.

    def forecast(self, heading, visible, *, after_hit=None):
        p = np.full(len(visible), target_search.DETECT)
        if self.copy:
            gap = np.full(len(p), SPAN)
            nearest = np.zeros(len(p))
            for past, eligible, seen in self.history:
                offset = abs(math.remainder(past - heading, math.tau))
                if offset < SPAN:
                    use = eligible & (offset <= gap)
                    gap[use], nearest[use] = offset, seen
            if after_hit is not None:
                offset = abs(math.remainder(after_hit - heading, math.tau))
                use = offset <= gap
                gap[use], nearest[use] = offset, 1.
            p += self.copy * (1. - gap / SPAN) * (nearest - p)
        return p * visible

    def observe(self, t, pos, yaw, seen, bearing, distance):
        exposure = yaw - .2 * (yaw - self.yaw) if self.history else yaw
        self.yaw = yaw
        visible, angle, depth = target_search.view(target_search.CENTRES, exposure)
        p = self.forecast(exposure, visible)
        if seen:
            self.recent = t
            error = ((angle - bearing) / math.radians(4.)) ** 2 + ((depth - distance) / (.08 * depth)) ** 2
            likelihood = p * np.exp(-.5 * error) / (.08 * depth)
            self.log_weight += np.log(np.maximum(1e-5, likelihood))
        else:
            self.log_weight += np.log1p(-p)
        self.history.append((exposure, visible, bool(seen)))
        return not seen

    def choose(self, t):
        origin = self.yaw + .08 * self.previous_turn
        turns = target_search.TURNS
        look, hold = origin + .72 * turns, origin + turns
        fields = target_search.view(target_search.CENTRES, look[:, None])[0]
        following = target_search.view(target_search.CENTRES, hold[:, None])[0]
        weight = softmax(self.log_weight)
        scores = np.empty(len(turns))
        for i, heading in enumerate(look):
            chance = self.forecast(heading, fields[i])
            if t + 1 - self.recent > mat_slam.EXPIRE:
                # The second factor only matters in cells where the hypothetical first report was possible.
                chance *= self.forecast(hold[i], following[i], after_hit=heading)
            scores[i] = weight @ chance
        best = np.flatnonzero(scores >= scores.max() - 1e-12)[0]
        return turns[best], scores


class Search(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, method, speeds):
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = four_post_trial.RULES["taper"]
        self.belief = Belief(method)

    def decide(self, o, teacher, previous, proposed):
        self.belief.previous_turn = previous[0, 0] * step_guard.TURN * world2d.DECIDE
        return super().decide(o, teacher, previous, proposed)
