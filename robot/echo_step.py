"""Exp314. Keep a useful step under clutter and a braking option under a solid return."""
import math

import numpy as np

from robot import return_scan
from spider import sonar_route, step_guard, world2d

LOOK = np.radians([24., -24., 0.])
RANGE_ERROR = .08


def obstacles(samples):
    """Project the whole history into the current body frame, never a range-limit reading."""
    x, y, yaw, _ = samples[-1]
    seen = samples[(samples[:, 3] > 0.) & (samples[:, 3] < world2d.SONAR_MAX)]
    cases = np.repeat(seen, 3, axis=0)
    cases[:, 3] = np.maximum(.02, cases[:, 3] + np.tile([-RANGE_ERROR, 0., RANGE_ERROR], len(seen)))
    return sonar_route.arcs(cases, x, y, yaw)


def admissible(points, previous, action):
    for gain in (1., 1.25):
        scale = np.array([1., gain, gain])
        if step_guard.clearance(points, previous * scale, *(action * scale)) == -np.inf:
            return False
    return True


def alternative(points, previous, wanted):
    """Closest admissible reduction or sidestep with positive progress along the intended translation."""
    turn, f, side = wanted
    speeds = np.array([step_guard.FORWARD if f > 0 else step_guard.BACK, step_guard.SIDE])
    goal = wanted[1:] * speeds
    choices = [(f / 2, side / 2), (f / 4, side / 4)]
    choices.extend((a, b) for a in (f / 2, 0.) for b in (-.25, .25, -.5, .5))
    for step in sorted(choices, key=lambda s: np.linalg.norm(s * speeds - goal)):
        candidate = np.array([turn, *step])
        if (step * speeds) @ goal > 0. and admissible(points, previous, candidate):
            return candidate
    return None


class Check:
    def __init__(self, arm):
        if arm not in ("wait", "look"):
            raise ValueError(arm)
        self.look = arm == "look"
        self.samples = []
        self.trigger = None
        self.declined = False
        self.unknown = self.changed = 0

    def observe(self, sample):
        self.samples.append(sample)

    def adjust(self, previous, action):
        now = len(self.samples) - 1
        yaw = self.samples[-1][2]
        since = now - return_scan.RATE
        if self.trigger is not None and now <= self.trigger + len(LOOK) * return_scan.RATE:
            since = self.trigger - return_scan.RATE
        points = obstacles(np.asarray(self.samples[max(0, since):]))
        if not len(points):
            self.unknown += 1
            action[1:] /= max(1., 4. * np.max(np.abs(action[1:])))
        safe = admissible(points, previous, action)
        if not safe and self.trigger is None:
            self.trigger = now
        if self.trigger is not None:
            i = (now - self.trigger) // return_scan.RATE
            if i < len(LOOK):
                aim = self.samples[self.trigger][2] + (LOOK[i] if self.look else 0.)
                action[:] = sonar_route.turn(math.remainder(aim - yaw, math.tau)), 0., 0.
                return
        if not safe:
            step = alternative(points, previous, action)
            if step is None:
                self.declined = True
                action[:] = 0.
            else:
                self.changed += 1
                action[:] = step
