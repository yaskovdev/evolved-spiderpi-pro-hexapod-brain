"""Exp427. During the existing spin, ask again about a side step only after a veto."""
import math

from robot import flank_trial, gain_choices, route_support

SEARCHES = ("reveal", "hold", "retry")
CHECKS = 5


class Scan(route_support.Scan):
    def __init__(self, speeds, search, predict=None):
        if search not in SEARCHES:
            raise ValueError(search)
        super().__init__(speeds, True, predict or (lambda x: None), "paired")
        self.recovery = search
        self.checks = []
        self.finished = False

    def check_step(self, i, heading):
        if i + 1 >= flank_trial.SECONDS:
            return False
        if self.tried is None:
            if not super().check_step(i, heading):
                return False
        else:
            if self.recovery == "reveal" or self.side is not None or self.finished:
                return False
            self.mode = "pause" if self.recovery == "hold" else "reveal"
            self.finished = len(self.checks) == CHECKS or abs(heading - self.checks[0][1]) >= math.pi / 2
        self.checks.append((i, heading))
        return True

    def select(self, scores):
        return "spinhold" if scores is None else gain_choices.compare(*scores)["gain"]
