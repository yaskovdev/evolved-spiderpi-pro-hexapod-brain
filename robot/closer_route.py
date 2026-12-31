"""Exp354. A second opportunity to choose a route, after moving on a straight first choice."""
import math

import numpy as np

from robot import route_menu, target_search
from spider import belief_step, sonar_route

RULES = ("pause", "stillplan", "look", "lookplan")


class Approach(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, rule):
        if rule not in RULES:
            raise ValueError(rule)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = .5
        self.look = rule in ("look", "lookplan")
        self.replan = rule in ("stillplan", "lookplan")
        self.departure = self.interrupt = self.again = None

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        if self.departure is not None and t == self.departure + 2 and self.offset[0] == 0.:
            x, y = belief_step.confirmed(teacher.memory)[0][0]
            if np.isfinite(x) and proposed[0, 3] <= 0.:
                self.interrupt = t
                self.centre = o["heading"][0] + math.atan2(y, x)
                self.buffer.clear()
        if self.interrupt is not None and self.replan and t == self.interrupt + len(self.looks):
            if np.isfinite(belief_step.confirmed(teacher.memory)[0][0, 0]) and proposed[0, 3] <= 0.:
                # Resume the ordinary chooser on the last look. The old goal displacement must not carry over.
                self.again = route_menu.Scan("residual", self.speeds)
                self.again.second_fraction = self.second_fraction
                self.again.start[0] = self.interrupt
                self.again.records = self.records
                self.again.buffer = self.buffer
                self.again.walls.extend(self.walls)
        if self.again is not None:
            return self.again.decide(o, teacher, previous, proposed)
        command, why = super().decide(o, teacher, previous, proposed)
        if self.departure is None and np.isfinite(self.offset[0]):
            self.departure = t
        if self.interrupt is not None and t < self.interrupt + len(self.looks):
            angle = self.centre + self.looks[t - self.interrupt] - o["heading"][0]
            command[0] = sonar_route.turn(math.remainder(angle, math.tau)) if self.look else 0., 0., 0.
            self.records[-1]["scan"][0] = True
            why[0] = belief_step.CHECK_PATH
        return command, why
