"""Exp388. Fit a translation prior from the command grid, not from the approach histories."""
import csv
from functools import lru_cache

import numpy as np

GAITS = {"spinhold": "omni5", "in20": "in20"}
FITS = ("diagonal", "coupled")


def inputs(commands):
    turn, forward, side = np.asarray(commands).T
    return np.stack((np.maximum(forward, 0.), np.minimum(forward, 0.), side, turn), axis=-1)


def fit(commands, velocities):
    x = inputs(commands)
    coupled, _, rank, _ = np.linalg.lstsq(x, velocities, rcond=None)
    if rank != 4 or not np.isfinite(coupled).all():
        raise ValueError("incomplete gait calibration")
    diagonal = np.zeros_like(coupled)
    diagonal[:2, 0] = np.linalg.lstsq(x[:, :2], velocities[:, 0], rcond=None)[0]
    diagonal[2, 1] = np.linalg.lstsq(x[:, 2:3], velocities[:, 1], rcond=None)[0][0]
    return dict(diagonal=diagonal, coupled=coupled)


@lru_cache(maxsize=1)
def load(path):
    from robot import gait_envelope

    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    models = {}
    for arm, gait in GAITS.items():
        group = [r for r in rows if r["arm"] == gait]
        commands = np.array([[float(r[k]) for k in ("turn", "ahead", "aside")] for r in group])
        np.testing.assert_array_equal(commands, gait_envelope.COMMANDS)
        if any(int(r["fall"]) for r in group):
            raise ValueError("fall on calibration floor")
        speed = np.array([[float(r[k]) for k in ("vx_mm_s", "vy_mm_s")] for r in group])
        models[arm] = fit(commands, speed / 1000.)
    return models


def estimate(command, *, scan, weights, speeds):
    """Express the estimated velocity in Pose.walked's command units. Never send it to the gait."""
    if not np.isfinite(scan.offset[0]):
        return command
    turn, forward, side = command
    vx, vy = (max(forward, 0.), min(forward, 0.), side, turn) @ weights
    return turn, vx / (speeds[0] if vx >= 0. else speeds[1]), vy / speeds[2]
