"""
The plain tripod gait of spider.check as a brain that follows the clock and ignores the senses, like the walking of
the Hiwonder SDK, tested on the same episodes as the evolved brains: python -m spider.baseline [gif]. With a gif path it
also records the gait on 5 cm bumps.
"""
import math
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

from spider.brains import BRAINS
from spider.check import tripod
from spider.evolve import TEST_SEEDS
from spider.walker import CLOCK_HZ, evaluate

BUMPS = (0.0, 0.0001, 0.02, 0.04, 0.06)


class TripodBrain:
    def __init__(self, params, hidden):
        self.zero = np.zeros(18)

    def __call__(self, x):
        t = math.atan2(x[0], x[1]) / (2 * math.pi * CLOCK_HZ)
        return tripod(self.zero, t)


BRAINS["tripod"] = TripodBrain


def main(gif=None):
    with Pool() as pool:
        row = [np.mean(pool.map(evaluate, [("tripod", np.zeros(1), 0, s, 10.0, 1.0, 0.0, h) for s in TEST_SEEDS]))
               for h in BUMPS]
    print("tripod, test on flat ground and bumps up to 0, 2, 4, 6 cm:", np.round(row, 2))
    if gif:
        from spider.show import main as show
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(f"{tmp}/tripod.npz", brain="tripod", params=np.zeros(1), hidden=0)
            show(f"{tmp}/tripod.npz", gif, 0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
