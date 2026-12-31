"""Exp393. Keep a velocity relative to the floor between the slow route decisions."""
import math

import numpy as np

from robot import late_command

METHODS = ("limit", "floor")


def adjust(command, angle, speeds, method):
    turn, forward, side = command
    if not angle or not (forward or side):
        return command
    front, back, left = speeds
    x, y = forward * (front if forward >= 0. else back), side * left
    c, s = math.cos(angle), math.sin(angle)
    u, v = c * x - s * y, s * x + c * y
    f, l = u / (front if u >= 0. else back), v / left
    scale = max(1., 2 * abs(f), 2 * abs(l))
    if method == "limit":
        if scale == 1.:
            return command
        f, l = forward, side
    return np.array([turn, f / scale, l / scale])


class Dispatch(late_command.Dispatch):
    def __init__(self, method, speeds):
        from robot.echo_clock import EVERY

        super().__init__("usual")
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.speeds = method, speeds
        self.every = EVERY
        self.heading = self.reference = self.previous = 0.
        self.held = self.zero

    def integrate(self, tick, pose, heading, command):
        # Extra odometry splits at delivery are not extra feedback samples.
        if tick % self.every == 0:
            self.heading = heading
        super().integrate(tick, pose, heading, command)

    def post(self, tick, demand, rest):
        super().post(tick, demand, rest)
        self.previous, self.reference = self.reference, self.heading

    def current(self, tick):
        if tick % self.every == 0 or tick == self.due:
            demand = super().current(tick)
            if demand is None:
                return None
            start = self.previous if tick < self.due else self.reference
            self.held = adjust(demand, start - self.heading, self.speeds, self.method)
        return self.held
