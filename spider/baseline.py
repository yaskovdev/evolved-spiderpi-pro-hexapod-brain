"""
Gaits that follow a clock and ignore the senses, tested on the same episodes as the evolved brains: the stock gaits of
the real robot (spider.stock) and a tripod with inverse kinematics. python -m spider.baseline tests them all;
python -m spider.baseline KIND GIF [TERRAIN] records one of them (with the nominal physics, on bumps up to TERRAIN m).
"""
import math
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

from spider.brains import BRAINS
from spider.model import COXA, LEGS, STAND_HEIGHT, leg_ik, leg_yaw, stand_pose
from spider.evolve import TEST_SEEDS
from spider.stock import GAITS, Gait
from spider.walker import CONTROL_HZ, evaluate

BUMPS = (0.0, 0.0001, 0.02, 0.04, 0.06)


def stock_brain(name):
    class StockBrain:
        """Plays a stock gait. It commands where the servo of the real robot would be at the end of the step."""

        def __init__(self, params, hidden):
            self.gait = Gait(name)
            self.steps = 0

        def __call__(self, x):
            self.steps += 1
            return self.gait(self.steps / CONTROL_HZ) - self.gait.stand

    return StockBrain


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


for _name in GAITS:
    BRAINS[_name] = stock_brain(_name)
BRAINS["ik-tripod"] = IkTripodBrain


def main(kind=None, gif=None, terrain=0.0):
    if kind:
        from spider.show import main as show
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(f"{tmp}/{kind}.npz", brain=kind, params=np.zeros(1), hidden=0)
            show(f"{tmp}/{kind}.npz", gif, terrain)
        return 0
    with Pool() as pool:
        for kind in (*GAITS, "ik-tripod"):
            row = [np.mean(pool.map(evaluate, [(kind, np.zeros(1), 0, s, 10.0, 1.0, 0.0, h) for s in TEST_SEEDS]))
                   for h in BUMPS]
            print(f"{kind}, test on flat ground and bumps up to 0, 2, 4, 6 cm:", np.round(row, 2))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
