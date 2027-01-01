"""Exp445. Ask about a possible body centre using only the measurements delivered by departure."""
import math

import numpy as np
from numba import njit

from robot import early_routes, path_correction, rank_routes, return_scan
from spider import forage2d, world2d

ROUTES = tuple(early_routes.PATHS)
FITS = ("field", "sweep", "echo", "sectors", "blind")
FIELDS = (*FITS, "yaw")
METHODS = (*FIELDS, "min")
CUTS = np.sin(np.radians([-45., -22., -8., 8., 22., 45.]))
COMMON, BINS, WIDTH = 6, len(CUTS) + 1, 8


def queries(reach):
    line = np.zeros((len(ROUTES), 4, 2))
    line[:, :, 0] = reach * np.array([0., .25, .75, 1.])
    line[:, 1:3, 1] = list(early_routes.PATHS.values())
    delta = np.diff(line, axis=1)
    points = line[:, :-1, None, :] + delta[:, :, None, :] * (np.arange(8)[:, None] / 8)
    samples = np.concatenate((points.reshape(len(line), -1, 2), line[:, -1:]), axis=1)
    return samples, np.linalg.norm(delta, axis=2).sum(1)


def beams(samples, walls, axis, *, sweep=False, yaw_only=False):
    if len(samples) != 1 + len(walls) * return_scan.RATE or len(walls) < len(return_scan.LOOKS):
        raise ValueError("missing poll or camera decision")
    xy = (samples[:, :2] - samples[-1, :2]) @ path_correction.axes(axis)
    if yaw_only:
        xy[:] = 0.
    yaw = samples[:, 2] - axis
    along = np.column_stack((np.cos(yaw), np.sin(yaw)))
    sonar = xy + world2d.SONAR_X * along
    sound = np.column_stack((sonar, along, samples[:, 3], np.zeros(len(samples))))
    # One 200 ms poll before each image delivery, including the last.
    eye = slice(return_scan.RATE - 1, None, return_scan.RATE)
    lens = xy[eye] + forage2d.CAMERA_X * along[eye]
    angles = yaw[eye, None] + forage2d.WALL_ANGLES
    if sweep:
        sound = sound[-return_scan.BLOCK:]
        lens, angles, walls = (x[-len(return_scan.LOOKS):] for x in (lens, angles, walls))
    clipped = walls <= forage2d.WALL_NEAR + .0005
    vision = np.column_stack((lens.repeat(walls.shape[1], axis=0), np.cos(angles).ravel(),
                              np.sin(angles).ravel(), walls.ravel(), clipped.ravel()))
    return sound, vision


@njit(cache=True)
def neighbourhood(points, rays, limit):
    result = np.zeros((len(points), BINS, WIDTH))
    for i, (x, y) in enumerate(points):
        for u, v, c, s, reading, clipped in rays:
            dx, dy = x - u, y - v
            radius = math.sqrt(dx * dx + dy * dy)
            if radius < 1e-12 or dx * c + dy * s < 0.:
                continue
            sine = (dx * s - dy * c) / radius
            b = np.searchsorted(CUTS, sine, side="right")
            cell = result[i, b]
            cell[0] = 1.
            if not 0. < reading < limit:
                continue
            residual = reading - radius
            distance = math.sqrt((dx - reading * c)**2 + (dy - reading * s)**2)
            first = not cell[1]
            if first or residual < cell[2]:
                cell[2] = residual
            if first or residual > cell[3]:
                cell[3] = residual
            if first or distance < cell[6]:
                cell[4], cell[5], cell[6], cell[7] = residual, sine, distance, clipped
            cell[1] = 1.
    return result.reshape(len(points), -1)


def site_features(history, scan, sites, *, sweep=False, yaw_only=False):
    samples, views, _ = history
    axis, reach = scan.axis[0], scan.distance[0]
    sound, vision = beams(samples, views[:, 4:11], axis, sweep=sweep, yaw_only=yaw_only)
    disc = views[-1, 11:13] @ path_correction.axes(axis - samples[-1, 2])
    shared = np.broadcast_to([*disc, reach, len(views)], (len(sites), 4))
    return np.column_stack((sites, shared, neighbourhood(sites, sound, world2d.SONAR_MAX),
                            neighbourhood(sites, vision, forage2d.WALL_REACH)))


def features(history, scan, *, sweep=False, yaw_only=False):
    points, lengths = queries(scan.distance[0])
    x = site_features(history, scan, points.reshape(-1, 2), sweep=sweep, yaw_only=yaw_only)
    return x, lengths


def columns(method):
    if method not in FIELDS:
        raise ValueError(method)
    keep = np.ones((2, BINS, WIDTH), bool)
    if method in ("blind", "sectors"):
        keep[0, :, 1:] = False
    if method in ("blind", "echo"):
        keep[1, :, 1:] = False
    return np.r_[np.ones(COMMON, bool), keep.ravel()]


def select(risks, lengths, allowance=.05):
    worst = risks.max(axis=-1)
    if worst.shape != lengths.shape or not np.isfinite(worst).all():
        raise ValueError("missing route risk")
    return ROUTES[np.argmin(np.where(worst <= worst.min() + allowance, lengths, np.inf))]


def evaluate(history, predictors):
    scan = rank_routes.replay(history)
    full, lengths = features(history, scan)
    risks = {}
    for method in FIELDS:
        x = full
        if method in ("sweep", "yaw"):
            x, _ = features(history, scan, sweep=method == "sweep", yaw_only=method == "yaw")
        f = predictors["field" if method == "yaw" else method]
        risks[method] = f(x[:, columns(method)]).reshape(len(ROUTES), -1)
    choices = {m: select(risks[m], lengths) for m in FIELDS}
    choices["min"] = select(risks["field"], lengths, 0.)
    return np.stack(list(risks.values())), lengths, choices
