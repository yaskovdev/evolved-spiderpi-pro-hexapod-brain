"""
A stall told from a walk without the pose (wiki Plan 28, experiment 255): walking, the body nods with each step, its
pitch rate (the gyro's x, degrees a second: the board's x points right, walk_brain.body_imu) spreading 9-14; pushing a
wall, a box or a chair's leg the legs still tread but the body stays, its pitch calming to 4-8. Over the robot's 12 pushes (robot/captures/stall-20261227) the pitch's spread
under CALM for WINDOW s, the commanded forward above AHEAD all that time, found every stall a median 2.2 s after the
contact (at most 3.2 s), and called 1 % of free walking a stall. Treading in place and turning calm the pitch too, so it
holds only walking forward. The MuJoCo model (robot/sim_robot.py) nods less, ~7 °/s walking free and 8.3
pushing a wall, so under --sim the flag means nothing. body_server.py feeds it each gait period's IMU sample, live_brain.py reads its flag.
"""
from collections import deque

WINDOW = 2.0
CALM = 8.0
AHEAD = 0.3


class Stall:
    def __init__(self, window=WINDOW, calm=CALM, ahead=AHEAD):
        self.window, self.calm, self.ahead = window, calm, ahead
        self.samples = deque()  # (time, pitch rate) since the forward command last dropped
        self.stalled, self.spread = False, None

    def add(self, t, pitch, forward):
        """One sample at t s: the pitch rate (°/s) and the forward command then; returns whether it is a stall now."""
        if forward <= self.ahead:
            self.samples.clear()
        else:
            self.samples.append((t, pitch))
            while self.samples[0][0] <= t - self.window:
                self.samples.popleft()
        full = len(self.samples) > 1 and self.samples[-1][0] - self.samples[0][0] >= 0.9 * self.window
        if full:
            rates = [r for _, r in self.samples]
            mean = sum(rates) / len(rates)
            self.spread = (sum((r - mean) ** 2 for r in rates) / len(rates)) ** 0.5
        else:
            self.spread = None
        self.stalled = full and self.spread < self.calm
        return self.stalled
