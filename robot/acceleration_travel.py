"""Exp439. Causal corrections to the applied-command odometer, without any floor or target readings."""
import numpy as np

from robot import joint_fit, joint_travel as travel
from robot.return_body import HZ

EXTRA = ("pace", "along", "across", "late")
FITS = (*travel.FITS, *EXTRA)
METHODS = (*travel.METHODS, *EXTRA)


def horizontal(log):
    if any(row[3] is None for row in log):
        raise ValueError("missing accelerometer sample")
    samples = np.array([(row[3][1], -row[3][0]) for row in log], dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("invalid accelerometer sample")
    return samples


def features(base, acceleration):
    steps = base[:, :2]
    if acceleration.shape != steps.shape:
        raise ValueError("one horizontal acceleration per gait tick required")
    length = np.linalg.norm(steps, axis=1)
    pace, along, across = np.zeros((3, len(steps)))
    for i in np.flatnonzero(length):
        window = slice(max(0, i + 1 - HZ), i + 1)
        pace[i] = length[window].mean() * HZ / .10
        # Project the whole window in the current step direction, not each sample's old direction.
        x, y = steps[i] / length[i]
        along[i], across[i] = (acceleration[window] @ [[x, -y], [y, x]]).std(axis=0) / .20
    late = np.zeros_like(along)
    late[HZ:] = along[:-HZ]
    history = np.column_stack((base, steps * pace[:, None]))
    result = {"pace": history}
    for name, cue in (("along", along), ("across", across), ("late", late)):
        result[name] = np.column_stack((history, steps * cue[:, None]))
    return result


def design(command, yaw_rate, demand, read, acceleration):
    prior, axes, terms = travel.local_features(command, yaw_rate, demand, read)
    terms.update(features(terms["fit"], acceleration))
    return prior, travel.world_terms(axes, terms)


def predict(command, yaw_rate, demand, read, acceleration, weights):
    prior, terms = design(command, yaw_rate, demand, read, acceleration)
    return travel.corrected(command, yaw_rate, prior, terms, weights, FITS)


def folds(approaches, resets):
    expected = {f"{arm}{i}" for i in range(1, 7) for arm in "ab"}
    if set(approaches) != expected or len(resets) != 14 or not all(k.startswith("reset") for k in resets):
        raise ValueError("expected six approach pairs and fourteen resets")
    for i in range(1, 7):
        test = (f"a{i}", f"b{i}")
        yield "pairs", i, sorted(expected.difference(test)), test
    yield "resets", 0, sorted(resets), sorted(expected)


def fit(equations, train):
    matrices = []
    for name in train:
        rows = equations[name]
        for _, x, y in rows:
            matrices.append((x, y, np.sqrt(len(rows))))
    return joint_fit.solve(matrices, FITS)
