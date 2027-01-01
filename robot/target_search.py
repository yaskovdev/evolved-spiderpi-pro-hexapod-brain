"""Exp324. Choose a view of an unconfirmed disc, never a substitute mark for the joint filter."""
import math

import numpy as np
from scipy.special import entr, softmax

from robot import route_forecast
from spider import belief_step, forage2d, mat_slam, sonar_route

ARMS = ("wait", "spin", "nomiss", "search")
TURNS = np.radians([0., 14., -14., 28., -28.])
DETECT = .55
ANGLES = np.radians(np.arange(0, 360, 4))
CENTRES = (np.arange(75, 196, 10)[:, None, None] / 100 *
           np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))).reshape(-1, 2)


def view(points, yaw):
    """Ranges from the lens, with the near limit measured along the optical axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = points.T
    ahead = c * x + s * y - forage2d.CAMERA_X
    bearing = np.arctan2(c * y - s * x, ahead)
    distance = np.hypot(ahead, c * y - s * x)
    visible = (np.abs(bearing) < forage2d.FIELD) & (ahead >= forage2d.MAT_NEAR) & (distance < forage2d.REACH)
    return visible, bearing, distance


def information(mass):
    """Mutual information between the centre and the binary event of a detection, in nats."""
    p = mass * DETECT
    return entr(p) + entr(1. - p) - mass * (entr(DETECT) + entr(1. - DETECT))


class Belief:
    def __init__(self, misses):
        self.misses = misses
        self.blank = set()
        self.log_weight = np.zeros(len(CENTRES))
        self.last = -np.inf
        self.unsupported = []
        self.origin = None

    def observe(self, t, pos, yaw, seen, bearing, distance):
        if self.origin is None:
            self.origin = pos.copy()
            self.initial = yaw
        self.yaw = math.remainder(yaw - self.initial, math.tau)
        c, s = math.cos(self.initial), math.sin(self.initial)
        self.points = CENTRES - (pos - self.origin) @ np.array([[c, -s], [s, c]])
        slot = round(self.yaw / TURNS[1]) % 26
        added = not seen and self.misses and slot not in self.blank
        if seen or added:
            visible, angle, depth = view(self.points, self.yaw)
            if seen:
                if not (np.isfinite(self.points).all() and math.isfinite(self.yaw)
                        and math.isfinite(bearing) and 0. < distance < math.inf):
                    raise ValueError("invalid sighting or pose")
                # A bad pose can put every surviving centre outside the view. This is
                # neither a blank nor evidence for any particular cell on this grid.
                if not np.isfinite(self.log_weight[visible]).any():
                    self.unsupported.append(t)
                    return False
                self.last = t
                self.log_weight[~visible] = -np.inf
                sd = .08 * depth[visible]
                error = ((bearing - angle[visible]) / math.radians(4.)) ** 2 + ((distance - depth[visible]) / sd) ** 2
                self.log_weight[visible] -= .5 * error + np.log(sd)
                if not np.isfinite(self.log_weight).any():
                    raise ValueError("sightings outside the support of the search grid")
            else:
                self.blank.add(slot)
                self.log_weight[visible] += math.log1p(-DETECT)
        return added

    def choose(self, t):
        visible, _, _ = view(self.points, self.yaw + TURNS[:, None])
        mass = visible @ softmax(self.log_weight)
        scores = DETECT * mass if t - self.last <= mat_slam.EXPIRE else information(mass)
        # Break symmetric ties towards the smallest turn, positive before negative.
        best = np.flatnonzero(scores >= scores.max() - 1e-12)[0]
        return TURNS[best], scores


class BeforeMark:
    """Run the route policy normally. Only intercept its commands before confirmation."""
    def __init__(self, arm, *route_args, hold=False):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*route_args)
        self.search = arm
        self.hold = hold
        self.belief = Belief(arm == "search") if arm in ("nomiss", "search") else None
        self.trigger = None
        self.views = []

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        command, reason = super().decide(o, teacher, previous, proposed)
        if self.start[0] >= 0 or proposed[0, 3] > 0.:
            return command, reason
        added = False
        if self.belief is not None:
            added = self.belief.observe(t, o["pos"][0], o["heading"][0], o["seen"][0],
                                        o["bearing"][0], o["distance"][0])
        if self.trigger is None and command[0, 1:].any():
            self.trigger = t
        original = command[0].copy()
        scores = np.full(len(TURNS), np.nan)
        angle = np.nan
        if self.trigger is not None:
            if self.belief is not None:
                angle, scores = self.belief.choose(t)
            elif self.search == "spin":
                _, pending = belief_step.relative_marks(teacher.memory)
                angle = math.atan2(*pending[0, ::-1]) if np.isfinite(pending[0, 0]) else TURNS[3]
            else:
                angle = 0.
            command[0] = 0. if self.hold and o["seen"][0] else sonar_route.turn(angle), 0., 0.
            reason[0] = belief_step.CHECK_MAT
        self.views.append((*original, added, angle, *scores))
        return command, reason


class Scan(BeforeMark, route_forecast.Selector):
    def __init__(self, arm, speeds, *, hold=False):
        super().__init__(arm, speeds, "simple", None, hold=hold)
