"""Exp328. A persistent raw miss changes neither visibility nor the bearing and range noise."""
import math

import numpy as np

from robot import target_search
from spider import forage2d

MODELS = ("independent", "view", "scene")
PARENTS = {"spinhold": "spin", "searchhold": "search"}
INITIAL = -2  # -1 means no earlier view, 0 is the first simulated exposure.


class Visible:
    """Run the original lens and occlusion tests before applying the raw miss."""
    @staticmethod
    def random(shape):
        return np.ones(shape)


class Detector:
    def __init__(self, seed, model):
        if model not in MODELS:
            raise ValueError(model)
        self.model = model
        self.coins = np.random.default_rng([seed, 328])
        self.log = []
        self.eligible = []

    def prime(self, bearing, distance, raw):
        if self.log or self.eligible:
            raise ValueError("the recorded exposure must come first")
        self.initial = bearing, distance, raw
        self.eligible.append(INITIAL)

    def sample(self, visible, bearing, distance, draw, coin):
        index = len(self.log)
        nearest, probability = -1, 0.
        if visible and self.eligible and self.model != "independent":
            if self.model == "scene":
                nearest, probability = self.eligible[-1], .9
            else:
                def gap(i):
                    b, d = self.initial[:2] if i == INITIAL else self.log[i][1:3]
                    return math.hypot((bearing - b) / math.radians(28), (distance - d) / .30)

                nearest = min(reversed(self.eligible), key=gap)
                probability = .9 * max(0., 1. - gap(nearest))
        copied = coin < probability
        raw = visible and draw > forage2d.MISS
        if copied:
            raw = self.initial[2] if nearest == INITIAL else self.log[nearest][-1]
        if visible:
            self.eligible.append(index)
        self.log.append((visible, bearing, distance, draw, coin, nearest, probability, copied, raw))
        return raw

    def __call__(self, body, tags, normals, gone, rng):
        if gone.shape != (1, 1):
            raise ValueError("expected one camera and one disc")
        draw = rng.random(gone.shape)[0, 0]
        seen, angle, depth, which = forage2d.camera(body, tags, normals, gone, Visible)
        seen[0] = self.sample(seen[0], angle[0], depth[0], draw, self.coins.random())
        return seen, angle, depth, np.where(seen, which, -1)


class Hold(target_search.Scan):
    """Leave the parent's observation and choice in the log. Override just the impending turn."""
    def __init__(self, arm, speeds):
        super().__init__(PARENTS[arm], speeds, hold=True)
