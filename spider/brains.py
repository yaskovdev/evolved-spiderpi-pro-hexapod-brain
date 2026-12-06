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
        return self._outputs(x, self.phase)[:, :3].ravel() * self.mirror.ravel()

    def _outputs(self, x, phase):
        """The modules' outputs (mirrored back for the right legs is up to the caller) for the clock shifted by phase."""
        legs = x[2:20].reshape(6, 3) * self.mirror
        gravity, gyro = x[20:23], x[23:26]
        cos, sin = np.cos(phase), np.sin(phase)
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
        return MAX_OFFSET * np.tanh(h @ self.w2[:, 1:].T + self.w2[:, 0])


class CpgBrain(ModularBrain):
    """
    ModularBrain without the shared clock: each leg has its own oscillator, as central pattern generators in animals.
    The oscillators run at an evolved frequency, pull towards an evolved phase difference from the legs next to them
    on the same side and from the leg opposite (Kuramoto coupling), and each leg's module has a fourth output that
    speeds up or slows down its own oscillator, so what the leg feels can shift its rhythm. The oscillators start
    almost in phase: any coordination between the legs is what the coupling and the feedback make of it. The state
    lives in the brain, which is built anew for every episode.
    """
    DT = 1 / 25

    @classmethod
    def parameter_count(cls, hidden):
        return (cls.MODULE_INPUTS + 1) * hidden + (hidden + 1) * 4 + 5

    def __init__(self, params, hidden):
        k = (self.MODULE_INPUTS + 1) * hidden
        self.w1 = params[:k].reshape(hidden, self.MODULE_INPUTS + 1)
        self.w2 = params[k:k + (hidden + 1) * 4].reshape(4, hidden + 1)
        rate, self.coupling, side_bias, opposite_bias, self.feedback = params[-5:]
        self.omega = 2 * math.pi * 1.5 * math.exp(np.clip(rate, -2, 2))
        self.side_bias, self.opposite_bias = math.pi * side_bias, math.pi * opposite_bias
        self.mirror = np.array([[1.0 if s > 0 else -1.0, 1.0, 1.0] for s in self.SIDE])
        self.oscillator = 0.01 * np.arange(6)

    def __call__(self, x):
        # The modules get the oscillator as if it were the clock at phase 0.
        out = self._outputs(np.concatenate(([0.0, 1.0], x[2:])), self.oscillator)
        drive = np.full(6, self.omega) + 2 * math.pi * self.feedback * out[:, 3] / MAX_OFFSET
        for i in range(6):
            for j, bias in ((self.FRONT[i], -self.side_bias), (self.BACK[i], self.side_bias),
                            (self.OPPOSITE[i], self.opposite_bias)):
                if j is not None:
                    drive[i] += 2 * math.pi * self.coupling * math.sin(self.oscillator[j] - self.oscillator[i] - bias)
        self.oscillator += drive * self.DT
        return (out[:, :3] * self.mirror).ravel()


BRAINS = {"flat": FlatBrain, "modular": ModularBrain, "cpg": CpgBrain}
