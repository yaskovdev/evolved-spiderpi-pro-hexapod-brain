"""Exp413. Keep or cross the side from which a blank search first acquired the mat."""
import math

from robot import blank_turn, early_routes, return_scan

SIDED = ("stay", "cross")


def transverse(start, end, axis):
    dx, dy = end[0] - start[0], end[1] - start[1]
    return dy * math.cos(axis) - dx * math.sin(axis)


def route(arm, shift):
    if arm not in SIDED:
        return arm
    if not shift:
        return "reveal"
    return "hold+36" if (shift > 0.) == (arm == "stay") else "hold-36"


class Scan(blank_turn.Scan):
    def __init__(self, speeds, arm):
        if arm not in ("reveal", *SIDED, *early_routes.PATHS):
            raise ValueError(arm)
        super().__init__(speeds, "reveal")
        self.arm_name = arm
        self.shift_m = self.choice = None

    def choose(self, i, points):
        if not self.lateral:
            return super().choose(i, points)
        # The normal belongs to the centre bearing, before Region can shift the endpoint.
        start = self.polls[(self.tried + 1) * return_scan.RATE]
        self.shift_m = transverse(start, self.polls[-1], self.axis[i])
        self.choice = route(self.arm_name, self.shift_m)
        original = super().choose(i, points)
        if self.choice == "reveal":
            return original
        first, second = early_routes.PATHS[self.choice]
        self.second_fraction = second / first if first else 0.
        return first
