"""Exp415. Rank the eligible approaches by clearance from the delivered sweep."""
import math

import numpy as np
from numba import njit

from robot import early_routes, early_trial, envelope_route, path_correction, rank_routes
from robot import return_scan, route_support, visual_route
from spider import world2d

METHODS = ("line", "follow", "parts")


def endpoints(reports, walls):
    """Place every site in the body frame at departure, not at the time of the reading."""
    samples = reports[-return_scan.BLOCK:]
    xy, yaw = samples[-1, :2], samples[-1, 2]
    echo = samples[:, 3]
    good = (echo > 0.) & (echo < world2d.SONAR_MAX)
    poses = samples[good]
    axis = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
    sites = [poses[:, :2] + (world2d.SONAR_X + echo[good, None]) * axis]
    # This buffer excludes the poll just before the first of the five one-second looks.
    camera = samples[return_scan.RATE - 2::return_scan.RATE]
    for (x, y, heading, _), view in zip(camera, walls[-len(return_scan.LOOKS):], strict=True):
        sites.append(visual_route.sites(view) @ path_correction.axes(heading).T + [x, y])
    return (np.vstack(sites) - xy) @ path_correction.axes(yaw)


def line(distance, first, second, rotation):
    points = np.array([[0., 0.], [.25 * distance, first], [.75 * distance, second], [distance, 0.]])
    return points @ rotation.T


def routes(scan, yaw, elapsed):
    seconds = early_trial.SECONDS - elapsed
    if seconds < 0:
        raise ValueError("departure after timeout")
    rotation = path_correction.axes(scan.axis[0] - yaw)
    distance = scan.distance[0]
    end = rotation[:, 0] * distance
    for first, second in early_routes.PATHS.values():
        poses = envelope_route.pursuit(end, 0, first, second_fraction=second / first if first else 0.,
                                       seconds=seconds, leg=0 if first else 2)
        yield line(distance, first, second, rotation), poses


@njit(cache=True)
def line_gap(sites, line):
    segment = np.inf
    for i in range(len(line) - 1):
        x, y = line[i]
        dx, dy = line[i + 1, 0] - x, line[i + 1, 1] - y
        d2 = dx * dx + dy * dy
        for u, v in sites:
            t = ((u - x) * dx + (v - y) * dy) / d2 if d2 else 0.
            t = min(1., max(0., t))
            segment = min(segment, (u - x - t * dx)**2 + (v - y - t * dy)**2)
    return math.sqrt(segment) - world2d.RADIUS


@njit(cache=True)
def closest(sites, line, poses, boxes):
    centre = parts = np.inf
    for x, y, yaw in poses:
        c, s = math.cos(yaw), math.sin(yaw)
        for u, v in sites:
            dx, dy = u - x, v - y
            centre = min(centre, dx * dx + dy * dy)
            a, b = dx * c + dy * s, dy * c - dx * s
            for box in boxes:
                px = max(box[0, 0] - a, a - box[1, 0])
                py = max(box[0, 1] - b, b - box[1, 1])
                if max(px, py) < parts:
                    gap = math.sqrt(px * px + py * py) if min(px, py) > 0. else max(px, py)
                    parts = min(parts, gap)
    return line_gap(sites, line), math.sqrt(centre) - world2d.RADIUS, parts


def forecast(scan, yaw, elapsed, sites, boxes):
    return np.array([closest(sites, line, poses, boxes) for line, poses in routes(scan, yaw, elapsed)]).T


def choose(scores, gaps):
    eligible = np.flatnonzero(rank_routes.checks(scores)[1:].all(axis=1))
    if gaps.shape != (len(METHODS), len(early_routes.PATHS)) or np.isnan(gaps).any():
        raise ValueError("invalid clearance matrix")
    if not len(eligible):
        return dict.fromkeys(METHODS, "spinhold")
    clean = scores[1:, rank_routes.TARGETS.index("clean")]
    choices = {}
    for method, row in zip(METHODS, gaps, strict=True):
        winner = max(eligible, key=lambda i: (row[i], clean[i]))
        choices[method] = rank_routes.MENU[winner + 1]
    return choices


class Scan(route_support.Scan):
    def __init__(self, speeds, move, predictor, boxes, method):
        super().__init__(speeds, move, predictor)
        self.boxes, self.ranking = boxes, method
        self.gaps = None

    def select(self, scores):
        sites = endpoints(np.asarray(self.polls), self.ranges)
        self.gaps = forecast(self, self.polls[-1][2], len(self.ranges), sites, self.boxes)
        return choose(scores, self.gaps)[self.ranking]
