"""
The brains a walker can have. Each control period a brain gets the same inputs, as the real robot could sense them:
the phase of a clock (sin, cos), the 18 servo angles as offsets from the stand, gravity in the body frame and the gyro.
It returns the 18 servo targets as offsets from the stand, in radians. Each kind is built from a flat parameter vector,
which is what the evolution searches.

The inputs x hold the INPUTS senses and then COMMANDS commands, each from -1 to 1: the rate to turn at (1 left), the
speed forward (1 forward) and the speed sideways (1 left). SteerBrain listens to the first, OmniBrain to all three.

Gravity comes from the accelerometer, which also feels the body shaking at every step, so it is smoothed the same way in
the model and on the robot: each sample moves the estimate GRAVITY_SMOOTHING of the way to it.
"""
import math

import numpy as np

from spider.model import LEGS

MAX_OFFSET = 0.7
INPUTS = 2 + 18 + 3 + 3
COMMAND = INPUTS
COMMANDS = 3
GRAVITY_SMOOTHING = 0.3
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
        h = np.tanh(self.w1[:, 0] + self.w1[:, 1:] @ x[:INPUTS])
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
    # How many of the commands the modules hear.
    COMMANDS = 0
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
        cos, sin = np.cos(self.phase), np.sin(self.phase)
        clock = np.stack((x[0] * cos + x[1] * sin, x[1] * cos - x[0] * sin), axis=1)
        return self._outputs(x, clock)[:, :3].ravel() * self.mirror.ravel()

    def _outputs(self, x, clock):
        """
        The modules' outputs (mirroring them back for the right legs is up to the caller), each module getting its row
        of clock (6 x 2) as its first two inputs.
        """
        legs = x[2:20].reshape(6, 3) * self.mirror
        gravity, gyro = x[20:23], x[23:26]
        m = np.empty((6, self.MODULE_INPUTS))
        m[:, 0:2] = clock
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
            if self.COMMANDS:
                # Mirrored, turning left is turning right, and going left is going right.
                m[i, 17] = x[COMMAND] * self.SIDE[i]
            if self.COMMANDS > 1:
                m[i, 18] = x[COMMAND + 1]
                m[i, 19] = x[COMMAND + 2] * self.SIDE[i]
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
        out = self._outputs(x, np.stack((np.sin(self.oscillator), np.cos(self.oscillator)), axis=1))
        drive = np.full(6, self.omega) + 2 * math.pi * self.feedback * out[:, 3] / MAX_OFFSET
        for i in range(6):
            for j, bias in ((self.FRONT[i], -self.side_bias), (self.BACK[i], self.side_bias),
                            (self.OPPOSITE[i], self.opposite_bias)):
                if j is not None:
                    drive[i] += 2 * math.pi * self.coupling * math.sin(self.oscillator[j] - self.oscillator[i] - bias)
        self.oscillator += drive * self.DT
        return (out[:, :3] * self.mirror).ravel()


class ReflexBrain(ModularBrain):
    """
    ModularBrain with no rhythm given at all: no clock, no oscillators. Instead of the clock each leg's module sees two
    values of its own memory, which it writes as two more outputs, so a leg can keep a state (say, swinging or
    standing). Any rhythm is what the loop through the body, the senses and the neighbouring legs makes, as in the
    reflex-based models of stick insects (Cruse's Walknet). The memory starts at zero for every episode.
    """

    @classmethod
    def parameter_count(cls, hidden):
        return (cls.MODULE_INPUTS + 1) * hidden + (hidden + 1) * 5

    def __init__(self, params, hidden):
        k = (self.MODULE_INPUTS + 1) * hidden
        self.w1 = params[:k].reshape(hidden, self.MODULE_INPUTS + 1)
        self.w2 = params[k:].reshape(5, hidden + 1)
        self.mirror = np.array([[1.0 if s > 0 else -1.0, 1.0, 1.0] for s in self.SIDE])
        self.memory = np.zeros((6, 2))

    def __call__(self, x):
        out = self._outputs(x, self.memory)
        self.memory = out[:, 3:] / MAX_OFFSET
        return (out[:, :3] * self.mirror).ravel()


class SteerBrain(ModularBrain):
    """
    ModularBrain that also hears the command, the rate to turn at, each module mirrored like the rest of its inputs:
    to turn, the legs of one side have to step differently from those of the other.
    """
    MODULE_INPUTS = ModularBrain.MODULE_INPUTS + 1
    COMMANDS = 1

    @classmethod
    def from_modular(cls, params, hidden):
        """The parameters of a ModularBrain as a SteerBrain that walks the same, deaf to the command."""
        return _deaf(params, hidden, ModularBrain.MODULE_INPUTS, cls.MODULE_INPUTS)


class OmniBrain(ModularBrain):
    """
    ModularBrain that hears all three commands (turn, forward, sideways), so it can be asked to go any way. The
    commands are mirrored for the right legs like the rest of their inputs: the turn and the sideways speed change sign,
    the forward speed does not.
    """
    MODULE_INPUTS = ModularBrain.MODULE_INPUTS + 3
    COMMANDS = 3

    @classmethod
    def from_modular(cls, params, hidden):
        """The parameters of a ModularBrain as an OmniBrain that walks the same, deaf to the commands."""
        return _deaf(params, hidden, ModularBrain.MODULE_INPUTS, cls.MODULE_INPUTS)

    @classmethod
    def from_steer(cls, params, hidden):
        """The parameters of a SteerBrain as an OmniBrain that walks the same, deaf to the new commands."""
        return _deaf(params, hidden, SteerBrain.MODULE_INPUTS, cls.MODULE_INPUTS)


def _deaf(params, hidden, inputs, wider):
    """The parameters of a modular brain whose modules have more inputs, the weights from the new ones zero."""
    k = (inputs + 1) * hidden
    w1 = params[:k].reshape(hidden, inputs + 1)
    return np.concatenate([np.hstack([w1, np.zeros((hidden, wider - inputs))]).ravel(), params[k:]])


BRAINS = {"flat": FlatBrain, "modular": ModularBrain, "cpg": CpgBrain, "reflex": ReflexBrain, "steer": SteerBrain,
          "omni": OmniBrain}
# Brains a run can start from, as another kind: (from, to) -> conversion of the parameters.
WIDER = {("modular", "steer"): SteerBrain.from_modular, ("modular", "omni"): OmniBrain.from_modular,
         ("steer", "omni"): OmniBrain.from_steer}


def smoothed_gravity(estimate, acceleration):
    """The next estimate of gravity's direction (body frame) from an accelerometer sample (g, body frame); None at first."""
    sample = -np.asarray(acceleration) / np.linalg.norm(acceleration)
    return sample if estimate is None else estimate + GRAVITY_SMOOTHING * (sample - estimate)
