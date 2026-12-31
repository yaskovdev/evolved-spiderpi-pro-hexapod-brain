"""Exp378. One local pause after a near echo, using only delivered readings and ticks."""
from robot.return_body import HZ
from spider import world2d

RULES = ("wait", "gap", "last", "twice")


class Pause:
    def __init__(self, rule):
        if rule not in RULES:
            raise ValueError(rule)
        self.rule = rule
        self.cut = self.due = None
        self.waiting = self.released = False
        self.quiet = self.valid = 0

    def brake(self, tick, end):
        if self.cut is not None:
            return False
        self.cut = tick
        due = ((tick + HZ - 1) // HZ + 1) * HZ
        if due > end:
            return False
        self.due = due
        self.waiting = True
        return True

    def lower(self, tick, echo):
        if not self.waiting:
            return False
        self.quiet = self.quiet + 1 if echo >= .25 else 0
        self.valid = self.valid + 1 if .25 <= echo < world2d.SONAR_MAX else 0
        if tick < self.due:
            return False
        if tick != self.due:
            raise ValueError("missed release decision")
        self.waiting = False
        self.released = {"wait": False, "gap": self.quiet >= 2, "last": self.valid >= 1,
                         "twice": self.valid >= 2}[self.rule]
        return not self.released
