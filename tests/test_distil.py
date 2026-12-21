import argparse

import numpy as np

from spider import distil, planner2d


def test_distil_leaves_the_motion_untaught_only_where_the_awake_robot_lies_down():
    # The inputs up to the asleep sense (planner2d's, without the near-plate senses) and it; the teacher's fourth
    # command lies down above 0. The output weights' motion rows move only if some decision teaches the motion.
    at_sleep = planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
    inputs, hidden, rng = at_sleep + 1, 4, np.random.default_rng(5)
    params = rng.normal(0, 0.3, hidden * (inputs + hidden) + 4 * (hidden + 1)).astype(np.float32)
    args = argparse.Namespace(hidden=hidden, sleep=1, window=5, plate_weight=1.0, lr=0.01, epochs=3, batch=8,
                              near_plate=False, forgetting=False, skip_lying_motion=True)

    def motion_rows(asleep, lies):
        x = rng.normal(0, 1, (4, 10, inputs)).astype(np.float32)
        x[..., at_sleep] = asleep
        y = np.full((4, 10, 4), 0.9, np.float32)
        y[..., 3] = 1 if lies else -1
        data = [(x, np.zeros((4, 10, hidden), np.float32), y, np.ones((4, 10), bool))]
        return distil.unpack(distil.train(params, data, inputs, args), inputs, hidden, 4)[1][:3]

    before = distil.unpack(params, inputs, hidden, 4)[1][:3]
    assert np.array_equal(motion_rows(0, True), before)
    assert not np.allclose(motion_rows(1, True), before)
    assert not np.allclose(motion_rows(0, False), before)
    args.skip_lying_motion = False
    assert not np.allclose(motion_rows(0, True), before)
