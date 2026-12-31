"""Exp355. Two decisions on different histories, trained backwards on paired six-leg outcomes."""
import math

import numpy as np

from robot import cause_report, echo_clock, region_trial, return_body, return_scan, route_menu, width_pair
from spider import forage2d

BRANCHES = ("spinhold", "look", "lookplan")
RULES = ("start", "finish", "bothsteps")
LIMIT = 1.5


def field(angle, distance):
    angle = (angle + np.pi) % math.tau - np.pi
    side = np.radians(14.)
    result = []
    for sector in (angle > side, abs(angle) <= side, angle < -side):
        values = distance[sector]
        near = values[(values > 0.) & (values < LIMIT)]
        result.extend((near.min(initial=LIMIT), len(near) / max(1, len(values))))
    return result


def window(samples, views, goal):
    """Only delivered sonar, gyro, seven sector ranges, filtered centre, planned endpoint and time."""
    if len(samples) != len(views) * return_scan.RATE:
        raise ValueError("incomplete sensor window")
    bearing = math.atan2(views[-1, 12], views[-1, 11])
    axis = samples[-1, 2] + bearing
    angle = samples[:, 2] - axis
    rays = angle[return_scan.RATE - 1::return_scan.RATE, None] + forage2d.WALL_ANGLES
    shift = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    return np.array([region_trial.SECONDS - views[-1, 0] / return_body.HZ, math.hypot(*views[-1, 11:13]),
                     abs(bearing), *shift, *field(angle, samples[:, 3]), *field(rays, views[:, 4:11])])


def prefix(signal, decision, start, end):
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    samples = signal[(ticks > start) & (ticks <= end), :4]
    views = decision[(decision[:, 0] > start) & (decision[:, 0] <= end)]
    return samples, views[:, :13], views[:, -2]


def proposal(samples, views):
    return cause_report.replay(samples, views[:, 4:11], views[-1, 11:13], route_menu.Scan("residual", None))


def features(samples, views, rest, departure, row):
    hz, n = return_body.HZ, len(return_scan.LOOKS)
    start = departure + 2 * hz
    release = start + n * hz
    if int(row["interrupt"]) != start or len(samples) != len(views) * return_scan.RATE:
        raise ValueError("wrong interruption clock")
    np.testing.assert_array_equal(views[:, 0], departure + hz * np.arange(1 - n, len(views) + 1 - n))
    scan, bend = proposal(samples[:return_scan.BLOCK], views[:n])
    if int(row["goal"]) != scan.goal or bend != float(row["bend"]) or bend != 0.:
        raise ValueError("different first choice")
    k = n + 2
    if len(views) < k or rest[k - 1] > 0. or not np.isfinite(views[k - 1, 11:13]).all():
        raise ValueError("missing first decision")
    first = window(samples[:k * return_scan.RATE], views[:k], scan.goal)
    if views[-1, 0] != release or rest[-1] > 0. or not np.isfinite(views[-1, 11:13]).all():
        if row["new_goal"] or row["new_bend"]:
            raise ValueError("late decision without the final report")
        return first, np.full(2 * len(first) + 1, np.nan)
    later, last = samples[k * return_scan.RATE:], views[k:]
    plan, bend = proposal(later, last)
    if int(row["new_goal"]) != plan.goal or float(row["new_bend"]) != bend:
        raise ValueError("different proposed route")
    return first, np.r_[first, window(later, last, plan.goal), bend]


def prefer(delta):
    touch, hit, clean = delta.T
    return (touch < 0.) & (hit >= 0.) & (clean > 0.)


def finish(second, y, train, test):
    available = np.isfinite(second).all(axis=1)
    fitted = train & available
    values = np.full((len(y), 3), np.nan)
    use = test & available
    if use.any():
        predict = width_pair.Predictor(second[fitted], y[fitted, 2] - y[fitted, 1])
        values[use] = predict(second[use])
    return values


def fold(first, second, y, folds, outer):
    test = folds == outer
    last = finish(second, y, ~test, test)
    # The first choice must pay for the second choice we can learn, not the better outcome in hindsight.
    switch = np.zeros(len(y), bool)
    for inner in np.unique(folds[~test]):
        held = folds == inner
        delta = finish(second, y, ~(test | held), held)
        switch[held] = prefer(delta[held])
    after = np.where(switch[~test, None], y[~test, 2], y[~test, 1])
    baseline = y[~test, 0]
    model = width_pair.Predictor(first[~test], np.column_stack((y[~test, 2] - baseline, after - baseline)))
    start, both = np.hsplit(model(first[test]), 2)
    return np.stack((start, last[test], both), axis=1)


def predict(first, second, y, folds, *, verify=False):
    changes = np.empty_like(y, dtype=float)
    for outer in np.unique(folds):
        held = folds == outer
        changes[held] = fold(first, second, y, folds, outer)
        if verify:
            swapped = y.copy()
            swapped[held] = y[held, ::-1]
            np.testing.assert_array_equal(changes[held], fold(first, second, swapped, folds, outer))
    start, finish_plan, look = (prefer(z) for z in changes.transpose(1, 0, 2))
    release = np.isfinite(second).all(axis=1)
    choices = np.column_stack((np.where(start, 1 + release.astype(int), 0),
                               1 + finish_plan.astype(int), np.where(look, 1 + finish_plan.astype(int), 0)))
    return changes, choices
