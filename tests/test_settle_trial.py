import numpy as np

from robot import settle_trial as trial
from spider import model


def test_finish_keeps_the_last_demand_until_standing_and_lowering_reach_the_servos():
    last = np.full(18, 500)
    log = [(.02, None, last - 10), (.06, None, last)]
    t = model.SERVO_DELAY + trial.PERIOD + np.array([-.08, -.02, .25, .55, 1.35, 2.2])
    first = (last - 10 - trial.B) / trial.K
    final = (last - trial.B) / trial.K
    stand, down = trial.pose(model.STAND_HEIGHT), trial.pose(.03)
    np.testing.assert_allclose(trial.demands(log, t, True),
                               [first, final, (final + stand) / 2, stand, (stand + down) / 2, down], atol=1e-12)
    np.testing.assert_allclose(trial.demands(log, t, False), [first, final, stand, stand, down, down], atol=1e-12)


def test_replay_anchors_only_the_increment_at_the_overhead_fix():
    start = np.array([.1, .3, 180.])
    half = np.sqrt(.5)
    q0 = np.array([3., 2., .1, half, 0., 0., half])
    q1 = np.array([3., 2.05, .02, 0., 0., 0., 1.])
    np.testing.assert_allclose(trial.predict(start, q0, q1), [.05, .3, 270.])
    np.testing.assert_allclose(trial.predict(start, q0, q0), start)
