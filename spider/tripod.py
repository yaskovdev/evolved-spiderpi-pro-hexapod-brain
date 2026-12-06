"""
A hand-made tripod gait with inverse kinematics, and a brain taught to imitate it.

Evolved from scratch under realistic penalties, the brain finds nothing better than standing still: a random network
only shuffles and slides. Starting the evolution from a network that already walks this gait avoids that; the evolution
can then change anything about it, since the network sees all its inputs from the start.
"""
import math

import numpy as np

from spider.model import COXA, LEGS, STAND_HEIGHT, leg_ik, leg_yaw, stand_pose
from spider.brains import INPUTS, MAX_OFFSET, OUTPUTS, FlatBrain

STEP = 0.08
LIFT = 0.04


def offsets(phase, step=STEP, lift=LIFT):
    """
    Servo offsets from the stand at a clock phase: legs lf, lb, rm swing forward lifted during the first half of the
    period while the others push back in a straight line, then the other way round.
    """
    stand = np.array(stand_pose()).ravel()
    out = np.zeros(OUTPUTS)
    for i, (_, hip, foot) in enumerate(LEGS):
        leg_phase = (phase + (0 if i % 2 == 0 else math.pi)) % (2 * math.pi)
        if leg_phase < math.pi:
            dx = step * (leg_phase / math.pi - 0.5)
            dz = lift * math.sin(leg_phase)
        else:
            dx = step * (0.5 - (leg_phase - math.pi) / math.pi)
            dz = 0.0
        fx, fy = foot[0] + dx - hip[0], foot[1] - hip[1]
        coxa = math.atan2(fy, fx) - leg_yaw(hip, foot)
        femur, tibia = leg_ik(math.hypot(fx, fy) - COXA, -STAND_HEIGHT + dz)
        out[3 * i:3 * i + 3] = np.array([coxa, femur, tibia]) - stand[3 * i:3 * i + 3]
    return np.clip(out, -MAX_OFFSET * 0.95, MAX_OFFSET * 0.95)


def imitate(hidden, iterations=20000, seed=0):
    """Parameters of a brain whose outputs follow offsets() from the clock inputs, with the other inputs ignored."""
    rng = np.random.default_rng(seed)
    phases = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    x = np.stack([np.sin(phases), np.cos(phases)], axis=1)
    y = np.arctanh(np.stack([offsets(p) for p in phases]) / MAX_OFFSET)
    w1 = rng.normal(0, 1, (hidden, 3))
    w2 = rng.normal(0, 0.1, (OUTPUTS, hidden + 1))
    params = [w1, w2]
    moments = [np.zeros_like(p) for p in params] + [np.zeros_like(p) for p in params]
    for t in range(1, iterations + 1):
        h = np.tanh(x @ w1[:, 1:].T + w1[:, 0])
        error = h @ w2[:, 1:].T + w2[:, 0] - y
        g2 = np.concatenate([error.sum(0)[:, None], error.T @ h], axis=1) / len(x)
        dh = (error @ w2[:, 1:]) * (1 - h * h)
        g1 = np.concatenate([dh.sum(0)[:, None], dh.T @ x], axis=1) / len(x)
        for k, (p, g) in enumerate(zip(params, (g1, g2))):
            m, v = moments[k], moments[k + 2]
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= 0.01 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    full_w1 = np.zeros((hidden, INPUTS + 1))
    full_w1[:, :3] = w1
    result = np.concatenate([full_w1.ravel(), w2.ravel()])
    assert len(result) == FlatBrain.parameter_count(hidden)
    return result, float(np.sqrt((error ** 2).mean()))
