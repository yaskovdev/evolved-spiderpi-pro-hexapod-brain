"""Exp389. Reconsider only the second waypoint using the reports delivered so far."""
from collections import deque
import math

import numpy as np

from robot import early_routes, path_correction, rank_routes, return_scan
from spider import belief_step, forage2d, sonar_route, world2d

PAIRS = {first: (arm.replace("hold", "taper"), arm)
         for arm, (first, _) in early_routes.PATHS.items() if arm.startswith("hold")}
METHODS = ("scan", "state", "update")
WINDOW = 5
SAMPLES = WINDOW * return_scan.RATE


def select(scores):
    if (scores.shape != (2, len(rank_routes.TARGETS)) or not np.isfinite(scores).all()
            or np.any((scores < 0.) | (scores > 1.))):
        raise ValueError("invalid event scores")
    clear, _, clean, _ = scores.T
    eligible = clear >= clear.max() - .05
    return int(np.where(eligible, clean, -np.inf).argmax())


def readings(values, reach):
    valid = (values > 0.) & (values < reach)
    return np.stack((np.where(valid, values, 0.), valid), axis=-1)


def features(scan, first, elapsed, reports, walls, command, target):
    """The scan ends at departure. Each new second has five soundings and one image."""
    n = min(elapsed, WINDOW)
    if n <= 0 or reports.shape != (n * return_scan.RATE, 4) or walls.shape != (n, 7):
        raise ValueError("incomplete or untrimmed turn history")
    old = scan.inputs[[rank_routes.MENU.index(a) for a in PAIRS[first]]]
    start = np.asarray(scan.buffer)[-1, :3]
    travel = (reports[:, :2] - start[:2]) @ path_correction.axes(start[2])
    heading = (reports[:, 2] - start[2] + math.pi) % math.tau - math.pi
    state = np.r_[elapsed, travel[-1], heading[-1], command, target]
    sound = np.column_stack((travel, heading, readings(reports[:, 3], world2d.SONAR_MAX)))
    images = readings(walls, forage2d.WALL_REACH)
    # Right-align by age. Distinguish padding, no return and an actual long range.
    history = np.column_stack((np.ones(n), sound.reshape(n, -1), images.reshape(n, -1)))
    history = np.pad(history, ((WINDOW - n, 0), (0, 0)))
    current = np.column_stack((old, np.tile(state, (2, 1))))
    update = np.column_stack((current, np.tile(history.ravel(), (2, 1))))
    if not np.isfinite(update).all():
        raise ValueError("invalid observations at first bend")
    return dict(scan=old, state=current, update=update)


class Approach(rank_routes.Scan):
    """Use the original first command and its feedback up to the waypoint transition."""
    def __init__(self, speeds, method, predict):
        super().__init__(speeds)
        self.turn_method, self.score = method, predict
        self.reports = deque(maxlen=SAMPLES)
        self.departure = self.turn = self.offer = self.selected = None

    def choose(self, i, points):
        self.departure = len(self.records)
        return super().choose(i, points)

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        action, reason = super().decide(o, teacher, previous, proposed)
        if self.original not in PAIRS or self.turn is not None or self.leg[0] == 0:
            return action, reason
        target = belief_step.confirmed(teacher.memory)[0][0]
        self.turn = t
        elapsed = t - self.departure
        n = min(WINDOW, elapsed)
        samples = np.asarray(self.reports)[-n * return_scan.RATE:]
        self.offer = features(self, self.original, elapsed, samples, np.asarray(self.walls)[-n:], previous[0], target)
        self.selected = select(self.score(self.offer[self.turn_method]))
        if self.selected:
            self.second_fraction = 1.
            yaw = o["heading"][0]
            goal = self.destination(0, target, yaw)
            action[0], self.leg[0] = sonar_route.follow(goal, self.axis[0] - yaw, self.distance[0], self.original,
                                                       0, self.speeds, second_fraction=self.second_fraction)
            self.records[-1]["leg"][0] = self.leg[0]
            sonar_route.brake(action[0], previous[0], o["reading"][0] if o["sonar_fresh"][0] else np.nan)
        return action, reason
