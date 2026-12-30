"""Exp338. Nav2 Approach on a single fresh range, with the gait's speeds and leg circle."""
import math

import numpy as np

from robot.floor_replay import live_brain
from spider import sonar_route, step_guard, world2d

SPEEDS = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
SLOWER = step_guard.FORWARD, step_guard.BACK, step_guard.SIDE
RATE = 10


def velocity(command, speeds):
    turn, forward, side = command
    return forward * (speeds[0] if forward >= 0 else speeds[1]), side * speeds[2], turn * step_guard.TURN


def fraction(command, echo, seconds=2, speeds=SPEEDS):
    """Return a multiplier for the whole demand. Never infer a direction from the range."""
    if not any(command) or not 0. < echo < world2d.SONAR_MAX:
        return 1.
    sites = sonar_route.arcs(np.array([[0., 0., 0., echo]]), 0., 0., 0.)
    vx, vy, omega = velocity(command, speeds)
    c, s = math.cos(omega / RATE), math.sin(omega / RATE)
    x = y = 0.
    steps = RATE * seconds
    for step in range(steps + 1):
        # Keep exact tangencies outside even when repeated additions round the pose inwards.
        if any((u - x)**2 + (v - y)**2 < r**2 - 1e-14 for u, v, r in sites):
            # Nav2 returns the start of the interval in which it first finds an intersection.
            return max(0, step - 1) / steps
        x, y = x + vx / RATE, y + vy / RATE
        vx, vy = c * vx - s * vy, s * vx + c * vy
    return 1.
