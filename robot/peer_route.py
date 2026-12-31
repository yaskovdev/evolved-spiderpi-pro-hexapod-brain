"""Exp384. Look towards a proposed wide route before committing to it."""
import math

import numpy as np

from robot import early_routes, rank_routes, return_scan
from spider import belief_step, sonar_route

SIDE = (.5, .5, -.5, -.5, 0.)


class Scan(rank_routes.Scan):
    def __init__(self, speeds, predict, *, step, read):
        super().__init__(speeds, predict)
        self.step, self.read = step, read
        self.begin = self.proposal = self.first_goal = None

    def choose(self, i, points):
        if self.begin is None:
            offset = super().choose(i, points)
            if abs(offset) >= .6:
                self.begin = len(self.records)
                self.proposal, self.first_goal = self.choice, self.goal
            return offset
        if self.read:
            return super().choose(i, points)

        # Keep the endpoint index and both offsets, not the old position of the body.
        self.goal = self.first_goal
        if self.goal:
            x, y = return_scan.GOALS[self.goal - 1]
            dx = self.distance[i] + x
            self.distance[i] = math.hypot(dx, y)
            self.shift_goal(i, math.atan2(y, dx))
        self.choice = self.proposal
        first, second = early_routes.PATHS[self.choice]
        self.second_fraction = second / first
        return first

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        action, why = super().decide(o, teacher, previous, proposed)
        if self.begin is None or t >= self.begin + len(self.looks):
            return action, why

        side = math.copysign(1., early_routes.PATHS[self.proposal][0])
        k = t - self.begin
        if not k:
            # The first departure command has not been sent. Start a fresh five-view window here.
            self.start[0] = t
            self.looks = return_scan.LOOKS * side
            self.buffer.clear()
            self.costs = np.empty(0)
            self.goal = self.leg[0] = 0
            self.shift.fill(0.)
            self.offset[0] = np.nan
            self.second_fraction = .5
            self.choice = None
            record = self.records[-1]
            record["scan"][0] = True
            record["bend"][0] = np.nan
            record["leg"][0] = 0
            target = belief_step.confirmed(teacher.memory)[0][0]
            action[0] = sonar_route.turn(math.atan2(*target[::-1])), 0., 0.
            why[0] = belief_step.CHECK_PATH
        if self.step:
            action[0, 2] = side * SIDE[k]
        return action, why
