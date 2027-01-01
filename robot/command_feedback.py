"""Exp438. One physical queue, four clocks for the navigator's history of its own commands."""
import csv
from functools import lru_cache
from hashlib import sha256

import numpy as np

from robot import late_command

OFFSETS = "bda61129768e7ccbeb378dada3d673adf2273e9018e6b805c663c4f78c4ddab8"
ESTIMATES = ("applied", "issued", "fixed", "reply")
DELAYS = ("ordinary", "hold")


@lru_cache(maxsize=1)
def switches(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != OFFSETS:
        raise ValueError("expected exp366 commands.tsv")
    first, later, long = [], [], []
    for r in csv.DictReader(data.decode().splitlines(), delimiter="\t"):
        if r["status"] == "switch":
            offset = int(r["tick"]) - int(r["now"]), int(r["ack"]) - int(r["now"])
            group = first if r["decision"] == "1" else later if offset[0] < 20 else long
            group.append(offset)
    if len(first) != 12 or len(later) != 93 or long != [(20, 21)]:
        raise ValueError("unexpected switch groups")
    return np.array(first), np.array(later)


def sample(path, seed, seconds):
    first, later = switches(path)
    rng = np.random.default_rng([seed, 438])
    return np.vstack((first[rng.integers(len(first))], later[rng.integers(len(later), size=seconds - 1)]))


class Dispatch(late_command.Dispatch):
    def __init__(self, clock, *, tape, delays, estimate):
        if clock != "usual" or delays not in DELAYS or estimate not in ESTIMATES:
            raise ValueError("unknown command or estimation clock")
        super().__init__(clock)
        self.tape, self.delays, self.estimate = tape, delays, estimate
        self.feedback = []
        self.switch = 0

    def delay(self, tick):
        gait, reply = map(int, self.tape[len(self.log)])
        if self.delays == "hold" and self.event is None and self.old[1:].any():
            self.event = tick
            gait, reply = 20, 21
        fixed = late_command.NORMAL if self.log else late_command.COLD
        self.switch = tick + dict(issued=0, fixed=fixed, reply=reply, applied=gait)[self.estimate]
        self.feedback.append((tick + reply, self.switch))
        return gait

    def integrate(self, tick, pose, heading, command):
        from robot.echo_clock import EVERY

        # A real gait change also calls integrate between polls. Even a split with
        # unchanged demand would leak the hidden switch through the velocity lag.
        if tick % EVERY or tick <= self.last:
            return
        if self.last < self.switch < tick and not np.array_equal(self.old, self.pending):
            super().integrate(self.switch, pose, self.yaw[self.switch], self.old)
        demand = self.old if tick <= self.switch else self.pending
        super().integrate(tick, pose, heading, demand)
