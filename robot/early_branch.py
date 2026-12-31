"""Exp425. Begin on the original path, then replace just its two waypoints at a fixed decision."""
import numpy as np

from robot import blank_turn, early_routes
from spider import belief_step


class Scan(blank_turn.Scan):
    def __init__(self, speeds, delay, path):
        super().__init__(speeds, "reveal")
        if delay <= 0 or path not in early_routes.PATHS:
            raise ValueError((delay, path))
        self.delay, self.path = delay, path
        self.leave = self.changed = None

    def choose(self, i, points):
        self.leave = len(self.records)
        return super().choose(i, points)

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        if self.leave is not None and t == self.leave + self.delay:
            target, _ = belief_step.relative_marks(teacher.memory)
            if o["alive"][0] and proposed[0, 3] <= 0. and np.isfinite(target[0, 0]):
                self.changed = t
                first, second = early_routes.PATHS[self.path]
                self.offset[0] = first
                self.leg[0] = 0 if first else 2
                self.second_fraction = second / first if first else 0.
        return super().decide(o, teacher, previous, proposed)
