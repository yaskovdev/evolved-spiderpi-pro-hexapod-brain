"""
The brains a walker can have. Each control period a brain gets the same inputs, as the real robot could sense them:
the phase of a clock (sin, cos), the 18 servo angles as offsets from the stand, gravity in the body frame and the gyro.
It returns the 18 servo targets as offsets from the stand, in radians. Each kind is built from a flat parameter vector,
which is what the evolution searches.
"""
import math

import numpy as np

from spider.model import LEGS

MAX_OFFSET = 0.7
INPUTS = 2 + 18 + 3 + 3
OUTPUTS = 18


class FlatBrain:
    """One hidden layer of tanh units between all the inputs and all the outputs."""

    @staticmethod
    def parameter_count(hidden):
        return (INPUTS + 1) * hidden + (hidden + 1) * OUTPUTS

    def __init__(self, params, hidden):
        k = (INPUTS + 1) * hidden
        self.w1 = params[:k].reshape(hidden, INPUTS + 1)
        self.w2 = params[k:].reshape(OUTPUTS, hidden + 1)

    def __call__(self, x):
        h = np.tanh(self.w1[:, 0] + self.w1[:, 1:] @ x)
        return MAX_OFFSET * np.tanh(self.w2[:, 0] + self.w2[:, 1:] @ h)


def _neighbours():
    """For each leg, the next leg forward and back on the same side (or None) and the leg opposite it."""
    side = [1 if hip[1] > 0 else -1 for _, hip, _ in LEGS]
    front, back, opposite = [], [], []
    for i, (_, hip, _) in enumerate(LEGS):
        same = sorted((j for j in range(6) if side[j] == side[i]), key=lambda j: LEGS[j][1][0])
        k = same.index(i)
        back.append(same[k - 1] if k > 0 else None)
        front.append(same[k + 1] if k + 1 < len(same) else None)
        opposite.append(min((j for j in range(6) if side[j] != side[i]),
                            key=lambda j: abs(LEGS[j][1][0] - hip[0])))
    return side, front, back, opposite


class ModularBrain:
    """
    One small network, the same for every leg, as insects have a ganglion per leg built the same way. A leg's module sees
    the clock shifted by the leg's own phase (evolved: nothing tells the legs to alternate), the leg's three angles, the
    body's tilt and rotation, where the leg is (front, middle, back) and the coxa and femur angles of the legs next to it
    and the femur angle of the leg opposite. The right legs see everything mirrored, so a module that walks the left
    side walks the right side too. Hundreds of parameters fewer than FlatBrain, and every gait it can make is symmetric
    in its build, though not necessarily in its phases.
    """
    MODULE_INPUTS = 2 + 3 + 3 + 3 + 1 + 2 + 2 + 1
    SIDE, FRONT, BACK, OPPOSITE = _neighbours()
    POSITION = [float(np.sign(round(hip[0], 3))) for _, hip, _ in LEGS]

    @classmethod
    def parameter_count(cls, hidden):
        return (cls.MODULE_INPUTS + 1) * hidden + (hidden + 1) * 3 + 6

    def __init__(self, params, hidden):
        k = (self.MODULE_INPUTS + 1) * hidden
        self.w1 = params[:k].reshape(hidden, self.MODULE_INPUTS + 1)
        self.w2 = params[k:k + (hidden + 1) * 3].reshape(3, hidden + 1)
        self.phase = math.pi * params[-6:]
        self.mirror = np.array([[1.0 if s > 0 else -1.0, 1.0, 1.0] for s in self.SIDE])

    def __call__(self, x):
        legs = x[2:20].reshape(6, 3) * self.mirror
        gravity, gyro = x[20:23], x[23:26]
        cos, sin = np.cos(self.phase), np.sin(self.phase)
        m = np.empty((6, self.MODULE_INPUTS))
        m[:, 0] = x[0] * cos + x[1] * sin
        m[:, 1] = x[1] * cos - x[0] * sin
        m[:, 2:5] = legs
        for i in range(6):
            left = self.SIDE[i] > 0
            # Mirroring across the body's xz plane flips the y of a vector and the x and z of a rotation.
            m[i, 5:8] = gravity if left else (gravity[0], -gravity[1], gravity[2])
            m[i, 8:11] = gyro if left else (-gyro[0], gyro[1], -gyro[2])
            m[i, 11] = self.POSITION[i]
            f, b = self.FRONT[i], self.BACK[i]
            m[i, 12:14] = legs[f, :2] if f is not None else 0.0
            m[i, 14:16] = legs[b, :2] if b is not None else 0.0
            m[i, 16] = legs[self.OPPOSITE[i], 1]
        h = np.tanh(m @ self.w1[:, 1:].T + self.w1[:, 0])
        out = MAX_OFFSET * np.tanh(h @ self.w2[:, 1:].T + self.w2[:, 0])
        return (out * self.mirror).ravel()


BRAINS = {"flat": FlatBrain, "modular": ModularBrain}
