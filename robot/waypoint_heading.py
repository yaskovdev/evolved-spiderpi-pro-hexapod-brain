"""Exp380. Face the current bend, turn before translating, or do both. Brake afterwards as usual."""
import math

from robot import route_menu, target_search
from spider import sonar_route

ARMS = ("path", "shim", "align")


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = .5
        self.face_path = arm != "shim"
        self.rotate_first = arm != "path"
        self.checked = None
        self.turning = False

    def steer(self, i, goal, heading):
        command, leg = super().steer(i, goal, heading)
        if leg == 2 or math.hypot(*goal) <= .35:
            return command, leg
        _, forward, side = command
        # The gait normalises forward and sideways velocities by different speeds.
        vx = forward * self.speeds[0 if forward >= 0. else 1]
        angle = math.atan2(side * self.speeds[2], vx)
        if self.rotate_first:
            if self.checked != leg:
                self.checked = leg
                self.turning = abs(angle) > .785
            elif abs(angle) <= .3925:
                self.turning = False
            if self.turning:
                return (sonar_route.turn(angle), 0., 0.), leg
        if self.face_path:
            return (sonar_route.turn(angle), forward, side), leg
        return command, leg
