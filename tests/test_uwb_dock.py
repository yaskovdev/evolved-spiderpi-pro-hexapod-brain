import math

from spider import uwb_dock


def test_the_walker_learns_its_own_step_errors_from_exact_ranges():
    # Exact ranges, but the steps counted 10 % off, the gyro 3 degrees off and the gait creeping: the walker fits its
    # errors along with the dock, so it lies within 3 cm on the first try.
    for seed in range(8):
        lies, seconds, miss = uwb_dock.trial(seed, mat=0.04, sigma=0.0, dh=0.15, scale=0.1, bias=0.0,
                                             heading=math.radians(3.0), lying=0.0, seconds=600.0)
        assert lies == 1 and miss < 0.03
