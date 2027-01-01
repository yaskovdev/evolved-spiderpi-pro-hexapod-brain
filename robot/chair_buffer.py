"""Exp462. Retain sonar readings between turns without advancing the client's cutoff."""
from collections import deque

import numpy as np

from robot import chair_turn, return_scan
from spider import world2d

EXTRA = ("stamp", "batch", "buffer", "nearest")
MISSING = (np.nan, np.nan, np.nan, world2d.SONAR_MAX)


def packet(samples, mode):
    if len(samples) != return_scan.RATE or mode not in EXTRA:
        raise ValueError("invalid packet or delivery")
    if mode == "batch":
        return [(np.nan, np.nan, np.nan, r) for _, _, _, r in samples]
    if mode == "buffer":
        return list(samples)
    output = [MISSING] * len(samples)
    if mode == "stamp":
        output[-1] = samples[-1]
    else:
        valid = [j for j, s in enumerate(samples) if 0. < s[3] < world2d.SONAR_MAX]
        if valid:
            j = min(valid, key=lambda i: samples[i][3])
            output[j] = samples[j]
    return output


def sender(mode, receive):
    pending = []

    def poll(sample):
        # Tick t is available to the local brake but not to the packet ending at t.
        if len(pending) == return_scan.RATE:
            receive(packet(pending, mode))
            pending.clear()
        pending.append(sample)

    return poll


class Scan(chair_turn.Scan):
    def __init__(self, mode, speeds):
        if mode not in EXTRA:
            raise ValueError(mode)
        super().__init__("joint", speeds)
        self.mode = mode
        self.packets = deque(maxlen=len(return_scan.LOOKS))
        self.sweep = None

    def route_points(self, i, x, y):
        self.sweep = np.vstack(self.packets)
        if self.mode == "batch":
            poses = np.asarray(self.buffer)[return_scan.RATE - 1::return_scan.RATE, :3]
            self.sweep[:, :3] = np.repeat(poses, return_scan.RATE, axis=0)
        return super().route_points(i, x, y, echoes=self.sweep)
