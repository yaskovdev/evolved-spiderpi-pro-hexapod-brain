"""Exp458. One search displacement, using only what the client receives at decisions."""
import math

import numpy as np

from robot import blank_turn, four_post_trial, recheck_search, route_menu, target_search
from spider import sonar_route, step_guard

MODES = ("wait", "step")


def clearance(samples, walls, previous):
    poses = np.asarray(samples)
    heading = poses[:, 2]
    exposed = heading - .2 * np.diff(heading, prepend=heading[0])
    camera = poses[:, :2], exposed, np.asarray(walls)
    gaps, _ = blank_turn.allowed(poses, camera, previous)
    return gaps


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, mode, speeds):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = four_post_trial.RULES["taper"]
        self.mode = mode
        self.snapshots, self.sectors, self.checks = [], [], []
        self.finished = False
        self.choice = self.side = None
        self.lateral = {}

    def decide(self, o, teacher, previous, proposed):
        command, reason = super().decide(o, teacher, previous, proposed)
        if self.finished or o["seen"][0] or self.start[0] >= 0 or proposed[0, 3] > 0.:
            self.finished = True
            return command, reason
        yaw = o["heading"][0]
        self.snapshots.append((*o["pos"][0], yaw, o["reading"][0]))
        self.sectors.append(o["walls"][0].copy())
        i = len(self.views) - 1
        if self.choice is None:
            if self.trigger is None or not self.checks and abs(yaw - self.snapshots[0][2]) < math.tau:
                return command, reason
            gaps = clearance(self.snapshots, self.sectors, previous[0])
            self.checks.append((i, gaps))
            if not gaps:
                first = self.checks[0][0]
                self.finished = (i - first == recheck_search.CHECKS
                                 or abs(yaw - self.snapshots[first][2]) >= math.pi / 2)
                return command, reason
            self.choice = i
            self.side = max(gaps, key=lambda s: (gaps[s], s))
        else:
            self.finished = True
            if self.mode == "step":
                arcs = sonar_route.arcs(np.asarray(self.snapshots), *o["pos"][0], yaw)
                if step_guard.clearance(arcs, previous[0], 0., 0., .5 * self.side) == -np.inf:
                    return command, reason
        command[0] = 0.
        if self.mode == "step":
            self.lateral[i] = command[0, 2] = .5 * self.side
        return command, reason
