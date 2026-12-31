"""Exp360. Score a menu from one delivered sweep. No scene or result enters a decision."""
import math

import numpy as np

from robot import cause_report, early_routes, early_trial, path_correction, return_body, return_causes
from robot import return_scan, route_forecast, route_menu, target_search, visual_route, width_pair
from spider import forage2d, world2d

MENU = ("spinhold", *early_routes.PATHS)
TARGETS = ("clear", "hit", "clean", "any_load")
PLAN = 10


def features(seconds, centre, aim, goal, bend, points, samples, walls, *, sides=False):
    centre_axis, centre_range = centre
    axis, distance = aim
    shifts = np.array([(bend, bend / 2), *early_routes.PATHS.values()])
    end = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    bearing = math.remainder(centre_axis - samples[-1, 2], math.tau)
    common = [early_trial.SECONDS - seconds, centre_range, bearing, *end, bend]
    plan = np.column_stack((np.tile(common, (len(shifts), 1)), shifts, abs(shifts)))

    poses = samples[return_scan.RATE - 1::return_scan.RATE, :3]
    omit = return_causes.compatible(walls, return_causes.edges(poses, *centre)).any(axis=0)
    echoes = points[:, :2] @ path_correction.axes(axis - centre_axis)
    full = visual_route.grid(samples, walls, axis, True)
    reduced = visual_route.grid(samples, np.where(omit, forage2d.WALL_REACH, walls), axis, True)
    lines = np.zeros((len(shifts), 4, 2))
    lines[:, :, 0] = distance * np.array([0., .25, .75, 1.])
    lines[:, 1:3, 1] = shifts
    gaps = [width_pair.segment_gaps(sites, lines, sides=sides) for sites in (echoes, full, reduced)]
    if sides:
        pairs = np.concatenate(gaps, axis=1)
        gaps = [pairs[..., 0].min(axis=-1), pairs.reshape(len(shifts), -1)]

    def pool(angle, ranges, limit):
        return route_forecast.pool((angle - axis + math.pi) % math.tau - math.pi, ranges, limit)

    # Retain presence as well as distance. No return is not evidence for a clear path.
    angles = poses[:, 2, None] + forage2d.WALL_ANGLES
    observation = np.r_[pool(samples[:, 2], samples[:, 3], world2d.SONAR_MAX),
                        pool(angles, walls, forage2d.WALL_REACH), bool(len(reduced))]
    return np.column_stack((plan, np.tile(observation, (len(shifts), 1)), *gaps))


def checks(scores):
    if scores.shape != (len(MENU), len(TARGETS)) or not np.isfinite(scores).all():
        raise ValueError("invalid route scores")
    clear, hit, clean, load = (scores - scores[0]).T
    return np.column_stack((clear > 0., hit >= 0., clean > 0., load >= 0.))


def select(scores, *, checked=True):
    """A relative order on each outcome, not a sum of incomparable logits."""
    eligible = checks(scores).all(axis=1)
    clean = scores[:, TARGETS.index("clean")]
    if not checked:
        return MENU[clean.argmax()]
    return MENU[np.where(eligible, clean - clean[0], 0.).argmax()]


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, predict=None, *, elapsed=None, checked=True, sides=False):
        super().__init__("spin", "residual", speeds, hold=True)
        self.second_fraction = .5
        self.elapsed, self.predict = elapsed, predict
        self.checked = checked
        self.sides = sides
        self.inputs = self.choice = self.original = None

    def choose(self, i, points):
        centre = self.axis[i], self.distance[i]
        self.original = super().choose(i, points)
        aim = self.axis[i], self.distance[i]
        seconds = len(self.records) + 1 if self.elapsed is None else self.elapsed
        self.inputs = features(seconds, centre, aim, self.goal, self.original, points,
                               np.asarray(self.buffer), np.asarray(self.walls), sides=self.sides)
        self.choice = "spinhold" if self.predict is None else select(self.predict(self.inputs), checked=self.checked)
        if self.choice == "spinhold":
            return self.original
        first, second = early_routes.PATHS[self.choice]
        self.second_fraction = second / first if first else 0.
        return first


def replay(history, predict=None, *, sides=False):
    reports, views, previous = history
    tick = int(views[-1, 0])
    if (len(previous) != tick or tick % return_body.HZ or len(views) != tick // return_body.HZ
            or reports.shape != (len(views) * return_scan.RATE + 1, 4) or views.shape[1] != 13):
        raise ValueError("wrong departure observations")
    scan, _ = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                  views[-1, 11:13], Scan(None, predict, elapsed=len(views), sides=sides))
    return scan
