"""
Tripod gaits that follow the clock and ignore the senses, tested on the same episodes as the evolved brains: the plain
one of spider.check (the coxa swings, the femur lifts) and one with inverse kinematics, like the walking of the
Hiwonder SDK. python -m spider.baseline [gif]: with a gif path it also records the second on 5 cm bumps.
"""
import math
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

from spider.brains import BRAINS
from spider.check import tripod
from spider.model import COXA, LEGS, STAND_HEIGHT, leg_ik, leg_yaw, stand_pose
from spider.evolve import TEST_SEEDS
from spider.walker import CLOCK_HZ, evaluate

BUMPS = (0.0, 0.0001, 0.02, 0.04, 0.06)


class TripodBrain:
    def __init__(self, params, hidden):
        self.zero = np.zeros(18)

    def __call__(self, x):
        t = math.atan2(x[0], x[1]) / (2 * math.pi * CLOCK_HZ)
        return tripod(self.zero, t)


class IkTripodBrain:
    """
    A tripod gait with inverse kinematics: each foot moves in a straight line along the body in stance and is lifted
    on the way back, so the stance feet do not need to slide.
    """
    STRIDE = 0.07
    LIFT = 0.03

    def __init__(self, params, hidden):
        self.stand = np.array(stand_pose()).ravel()

    def __call__(self, x):
        phase = math.atan2(x[0], x[1]) / (2 * math.pi) % 1
        angles = []
        for i, (_, hip, foot) in enumerate(LEGS):
            p = (phase + (0 if i % 2 == 0 else 0.5)) % 1
            if p < 0.5:
                along, lift = self.STRIDE * (0.5 - 2 * p), 0.0
            else:
                along, lift = self.STRIDE * (2 * p - 1.5), self.LIFT * math.sin(2 * math.pi * (p - 0.5))
            dx, dy = foot[0] + along - hip[0], foot[1] - hip[1]
            coxa = math.atan2(dy, dx) - leg_yaw(hip, foot)
            angles += [coxa, *leg_ik(math.hypot(dx, dy) - COXA, -STAND_HEIGHT + lift)]
        return np.array(angles) - self.stand


BRAINS["tripod"] = TripodBrain
BRAINS["ik-tripod"] = IkTripodBrain


def main(gif=None):
    with Pool() as pool:
        for kind in ("tripod", "ik-tripod"):
            row = [np.mean(pool.map(evaluate, [(kind, np.zeros(1), 0, s, 10.0, 1.0, 0.0, h) for s in TEST_SEEDS]))
                   for h in BUMPS]
            print(f"{kind}, test on flat ground and bumps up to 0, 2, 4, 6 cm:", np.round(row, 2))
    if gif:
        from spider.show import main as show
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(f"{tmp}/tripod.npz", brain="ik-tripod", params=np.zeros(1), hidden=0)
            show(f"{tmp}/tripod.npz", gif, 0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
