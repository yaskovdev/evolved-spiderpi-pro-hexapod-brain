"""Exp426. Resolve a two-second fork using only the readings received by that decision."""
import math

import numpy as np

from robot import early_branch, family_fit, path_correction, rank_routes, return_body, return_scan
from spider import belief_step, forage2d, world2d

METHODS = ("scan", "state", "back", "echo", "sectors", "update")
HISTORIES = ("goal", "orders", "motion", "state", "view", "sent", "track", "update")
DELAY = 2
POLLS = DELAY * return_scan.RATE


def ranges(values, reach):
    valid = (values > 0.) & (values < reach)
    return np.stack((np.where(valid, values, 0.), valid), axis=-1).ravel()


def observe(inputs, reports, walls, commands, seen, targets):
    if (reports.shape != (2 * POLLS, 4) or walls.shape != (2 * DELAY, 7) or commands.shape != (DELAY, 3)
            or seen.shape != (DELAY,) or targets.shape != (DELAY, 2)):
        raise ValueError("incomplete reading window")
    origin = reports[POLLS - 1, :3]
    recent = reports[POLLS:, :3]
    travel = (recent[:, :2] - origin[:2]) @ path_correction.axes(origin[2])
    yaw = (recent[:, 2] - origin[2] + math.pi) % math.tau - math.pi
    state = np.r_[np.column_stack((travel, yaw)).ravel(), commands.ravel(), seen, targets.ravel()]
    if not np.isfinite(state).all():
        raise ValueError("missing motion or filtered target")
    echoes = ranges(reports[:, 3], world2d.SONAR_MAX).reshape(2, -1)
    sectors = ranges(walls, forage2d.WALL_REACH).reshape(2, -1)
    return family_fit.mark_default(inputs), state, echoes, sectors


def design(observation, method):
    if method not in METHODS and method not in HISTORIES:
        raise ValueError(method)
    scan, state, echoes, sectors = observation
    index = 0 if method == "back" else 1
    if method in HISTORIES:
        state = state.copy()
        if method in ("goal", "orders", "view", "sent"):
            state[:3 * POLLS] = 0.
        if method in ("goal", "motion", "view", "track"):
            state[3 * POLLS:3 * (POLLS + DELAY)] = 0.
    both = method in ("back", "view", "sent", "track", "update")
    context = np.r_[state * (method != "scan"), echoes[index] * (both or method == "echo"),
                    sectors[index] * (both or method == "sectors")]
    return np.column_stack((scan, np.tile(context, (len(scan), 1))))


def replay(history, departure):
    reports, views, actions = history
    tick = departure + DELAY * return_body.HZ
    expected = departure + np.arange(1 - DELAY, DELAY + 1) * return_body.HZ
    if (len(actions) != tick or departure % return_body.HZ or len(views) != tick // return_body.HZ
            or not np.array_equal(views[-2 * DELAY:, 0], expected)
            or len(reports) != len(views) * return_scan.RATE + 1):
        raise ValueError("expected the history through the fork, not the new command")
    commands = actions[departure::return_body.HZ]
    np.testing.assert_array_equal(actions[departure:], commands.repeat(return_body.HZ, axis=0))
    original = rank_routes.replay((reports[:-POLLS], views[:-DELAY], actions[:departure]))
    return observe(original.inputs, reports[-2 * POLLS:], views[-2 * DELAY:, 4:11], commands,
                   views[-DELAY:, 1], views[-DELAY:, 11:13])


class Scan(early_branch.Scan):
    def __init__(self, speeds, seconds, method, predict):
        super().__init__(speeds, DELAY, "spinhold")
        self.seconds, self.branch_method, self.predict = seconds, method, predict
        self.seen_flags, self.targets, self.commands = [], [], []
        self.initial = self.observation = self.predictions = None

    def choose(self, i, points):
        centre = self.axis[i], self.distance[i]
        original = super().choose(i, points)
        self.initial = rank_routes.features(self.leave + 1, centre, (self.axis[i], self.distance[i]), self.goal,
                                            original, points, np.asarray(self.buffer), np.asarray(self.walls))
        return original

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        if self.leave is not None and self.leave < t <= self.leave + DELAY:
            target = belief_step.confirmed(teacher.memory)[0][0]
            self.targets.append(target.copy())
            self.seen_flags.append(o["seen"][0])
            if (t == self.leave + DELAY and t + 1 < self.seconds and o["alive"][0]
                    and proposed[0, 3] <= 0. and np.isfinite(target[0])):
                # The parent appends this camera report only after we have chosen.
                walls = np.vstack((*self.walls, o["walls"][0]))[-2 * DELAY:]
                self.observation = observe(self.initial, np.asarray(self.polls[-2 * POLLS:]), walls,
                                           np.asarray(self.commands), np.asarray(self.seen_flags),
                                           np.asarray(self.targets))
                self.predictions = self.predict(design(self.observation, self.branch_method))
                self.path = rank_routes.select(self.predictions)
        command, reason = super().decide(o, teacher, previous, proposed)
        if self.leave is not None and self.leave <= t < self.leave + DELAY:
            self.commands.append(command[0].copy())
        return command, reason
