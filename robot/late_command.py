"""Exp367. A requested action is not yet the one the legs execute."""
import numpy as np

CLOCKS = ("now", "usual", "hold", "tread")
COLD, NORMAL, LONG = 8, 2, 20


class Dispatch:
    def __init__(self, clock):
        if clock not in CLOCKS:
            raise ValueError(clock)
        self.clock = clock
        self.log = []
        self.yaw = []
        self.event = None
        self.start = self.due = self.last = 0
        self.rest = False
        self.zero = np.zeros(3)
        self.old = self.pending = self.zero

    def delay(self, tick):
        late = self.clock in ("hold", "tread") and self.event is None and self.old[1:].any()
        if late:
            self.event = tick
            return LONG
        if self.clock == "now":
            return 0
        return COLD if not self.log else NORMAL

    def post(self, tick, demand, rest, *, proposal=None):
        if tick < 0 or self.log and tick <= self.due:
            raise ValueError("overlapping decisions")
        self.old = self.pending
        self.start = tick
        self.due = tick + self.delay(tick)
        self.rest = rest
        self.pending = self.zero if rest else demand.copy()
        self.log.append((tick, self.due, *self.pending, rest))

    def current(self, tick):
        if tick >= self.due:
            return None if self.rest else self.pending
        if self.clock == "tread" and tick >= self.start + NORMAL:
            return self.zero
        return self.old

    def integrate(self, tick, pose, heading, command):
        from robot.echo_clock import HZ

        if tick > self.last:
            pose.walked(command, pose.heading, heading, (tick - self.last) / HZ, elapsed=True)
            self.last = tick
