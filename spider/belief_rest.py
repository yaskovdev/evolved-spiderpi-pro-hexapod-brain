"""Exp304: compare lying now with taking the selected step, without another sighting."""
import numpy as np
from scipy.stats import qmc

from spider import belief_return, belief_step, landing, mat_slam, step_guard, world2d

DRAWS = qmc.MultivariateNormalQMC(np.zeros(2), seed=304).random(256)


def motion(previous, command, speeds):
    """One free step, with velocity initially at the last demand, in the current body frame."""
    odom = belief_return.Odometry(len(command), speeds)
    f = previous[:, 1]
    odom.velocity[:, 0] = f * np.where(f > 0., odom.forward, odom.back)
    odom.velocity[:, 1] = previous[:, 2] * odom.side
    t = command[:, 0]
    yaw = world2d.DECIDE * (step_guard.TURN * t + world2d.REAL_TURN_SKEW * np.abs(t)
                            + world2d.REAL_CURVE * np.maximum(0., command[:, 1]))
    odom.walk(command, yaw)
    return odom.pos, yaw


def relative(memory, rows, nearest, target, step):
    """Joint covariance of mark minus body now and after translation, both in today's body axes."""
    slam = memory.mat_slam
    k = mat_slam.BASE + 2 * nearest
    ids = np.column_stack((np.broadcast_to(np.arange(mat_slam.BASE), (len(rows), mat_slam.BASE)), k, k + 1))
    cov = slam.p[rows[:, None, None], ids[:, :, None], ids[:, None, :]]
    h = memory.heading[rows]
    c, s = np.cos(h), np.sin(h)
    x, y = target.T
    zero = np.zeros(len(rows))
    j = np.stack((np.column_stack((-c, -s, y, zero, c, s)),
                  np.column_stack((s, -c, -x, zero, -s, c))), axis=1)
    now = j @ cov @ j.transpose(0, 2, 1)
    # The old heading error rotates the step too, so its derivative above stays the same.
    j[:, :, 3] = -step
    after = target - (1. + slam.mean[rows, 3:4]) * step
    perp = np.stack((after[:, 1], -after[:, 0]), axis=1)
    noise = mat_slam.Q_WALK * np.eye(2) + mat_slam.Q_TURN * perp[:, :, None] * perp[:, None, :]
    future = j @ cov @ j.transpose(0, 2, 1) + np.linalg.norm(step, axis=1)[:, None, None] * noise
    return now, after, future


def chance(mean, cov, turn=None):
    """Same normal draws in the same axes on both sides of a small change in covariance."""
    values, axes = np.linalg.eigh(cov)
    if values.min() < -1e-10:
        raise ValueError("negative relative variance")
    root = (axes * np.sqrt(np.maximum(values, 0.))[:, None, :]) @ axes.transpose(0, 2, 1)
    points = mean[:, None, :] + DRAWS @ root
    if turn is not None:
        c, s = np.cos(turn), np.sin(turn)
        points = points @ np.stack((np.column_stack((c, -s)), np.column_stack((s, c))), axis=1)
    return np.mean(landing.overlap(points) >= 0., axis=1)


def options(memory, previous, command, awake, speeds):
    target, nearest = belief_step.confirmed(memory)
    gap = np.linalg.norm(target, axis=1)
    rows = np.flatnonzero(awake & np.isfinite(gap))
    now, next_step = np.zeros(len(gap)), np.zeros(len(gap))
    if len(rows):
        step, turn = motion(previous[rows], command[rows], speeds)
        cov, after, future = relative(memory, rows, nearest[rows], target[rows], step)
        now[rows] = chance(target[rows], cov)
        next_step[rows] = chance(after, future, turn)
    return dict(gap=gap, now=now, next_step=next_step, wide=awake & (gap <= .10),
                choice=(now >= .75) | ((now >= .50) & (next_step <= now + .02)))
