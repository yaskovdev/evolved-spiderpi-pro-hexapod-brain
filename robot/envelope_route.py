"""Exp352. Score two approaches without any observations after the initial sweep."""
import math

import numpy as np

from robot import mirror_route, path_correction, return_scan
from robot.floor_replay import live_brain
from spider import sonar_route, step_guard, world2d

SHAPES = ("circle", "box", "parts")
RULES = (*SHAPES, "clear")


def pursuit(target, goal, bend, *, second_fraction=.5, seconds=24, leg=0, orders=None):
    end = np.array(target, float)
    if goal:
        end += path_correction.axes(math.atan2(*end[::-1])) @ return_scan.GOALS[goal - 1]
    axis, distance = math.atan2(*end[::-1]), np.linalg.norm(end)
    pose = live_brain.Pose()
    speeds = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
    trajectory = [(0., 0., 0.)]
    for _ in range(seconds):
        local = path_correction.axes(pose.heading).T @ (end - pose.pos)
        if np.linalg.norm(local) <= .05:
            break
        command, leg = sonar_route.follow(local, axis - pose.heading, distance, bend, leg, speeds,
                                          second_fraction=second_fraction)
        if orders is not None:
            orders.append(command)
        for _ in range(10):
            yaw = pose.heading + .1 * command[0] * step_guard.TURN
            pose.walked(command, pose.heading, yaw, .1)
            trajectory.append((*pose.pos, yaw))
    return np.asarray(trajectory)


def rectangle(points, boxes):
    centre = boxes.mean(axis=1)
    half = (boxes[:, 1] - boxes[:, 0]) / 2
    d = np.abs(points[:, None, :] - centre) - half
    x, y = d[..., 0], d[..., 1]
    return np.hypot(x.clip(min=0.), y.clip(min=0.)) + np.minimum(0., np.maximum(x, y))


def gaps(sites, poses, boxes):
    delta = sites[None, :, :] - poses[:, None, :2]
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    axes = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    local = (delta @ axes).reshape(-1, 2)
    whole = np.stack((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)))
    return np.array([np.linalg.norm(local, axis=1).min(initial=np.inf) - world2d.RADIUS,
                     rectangle(local, whole[None]).min(initial=np.inf),
                     rectangle(local, boxes).min(initial=np.inf)])


def forecast(samples, target, goal, bend, boxes):
    x, y, yaw = samples[-1, :3]
    arcs = sonar_route.arcs(samples, x, y, yaw)
    sites = arcs.reshape(-1, len(sonar_route.BEARINGS), 3)[:, len(sonar_route.BEARINGS) // 2, :2]
    paths = pursuit(target, goal, bend), pursuit(target, mirror_route.reflected(goal), -bend)
    scores = np.stack([gaps(sites, path, boxes) for path in paths])
    return paths, scores


def choices(scores):
    original, other = scores
    flips = dict(zip(SHAPES, other > original + 1e-12, strict=True))
    flips["clear"] = flips["parts"] and original[2] <= 0. < other[2]
    return flips
