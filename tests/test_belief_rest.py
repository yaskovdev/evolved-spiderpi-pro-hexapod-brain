from types import SimpleNamespace

import numpy as np

from robot import lie_check, rest_trial
from spider import belief_rest, belief_return, forage2d, mat_slam


def test_prediction_keeps_shared_pose_and_step_errors():
    slam = mat_slam.MatSlam(1, 2)
    slam.mean[0] = [1., 2., .2, .1, 0., 0., 1., 2.2]
    slam.known[0, 1] = True
    # The mark, robot and heading drift together. A long step and a distant mark share another error.
    modes = np.array([[1., 0., .2, 0., 0., 0., .96, 0.], [0., 0., 0., .2, 0., 0., 0., .02]])
    slam.p[0] = modes.T @ modes
    memory = SimpleNamespace(heading=np.array([np.pi / 2]), mat_slam=slam)
    target, cov = lie_check.relative(slam.mean[0], slam.p[0], memory.heading[0] - .2, 1)
    now, after, future = belief_rest.relative(memory, np.array([0]), np.array([1]), target[None],
                                              np.array([[.10, 0.]]))
    np.testing.assert_allclose(now[0], cov, atol=1e-12)
    np.testing.assert_allclose(after[0], [.09, 0.], atol=1e-12)
    np.testing.assert_allclose(future[0, 0, 0], .10 * mat_slam.Q_WALK, atol=1e-12)


def test_a_veto_can_be_an_opportunity_to_finish_not_an_instruction_to_lie():
    slam = mat_slam.MatSlam(5, 1)
    slam.mean[:, 4] = [.17, .17, .42, .01, .01]
    slam.p[:, 4, 4] = .12**2
    slam.known[:4, 0] = True
    slam.count[4, 0] = 1
    memory = SimpleNamespace(pos=slam.mean[:, :2], heading=np.zeros(5), mat_slam=slam)
    command = np.zeros((5, 3))
    command[1, 1] = 1.
    result = belief_rest.options(memory, np.zeros_like(command), command, np.ones(5, bool), (.188, .160, .088))
    np.testing.assert_array_equal(result["choice"], [True, False, False, True, False])
    np.testing.assert_array_equal(result["wide"], [False, False, False, True, False])


def test_a_turn_can_lose_overlap_without_translation():
    target, cov = np.array([[.22, 0.]]), np.zeros((1, 2, 2))
    assert belief_rest.chance(target, cov)[0] == 1.
    assert belief_rest.chance(target, cov, np.array([np.pi / 2]))[0] == 0.


def test_early_rest_drops_the_replaced_collision_but_not_an_earlier_touch():
    t, n = belief_return.LIMIT, 3
    touch = np.zeros((t, n), int)
    touch[4, 0] = touch[5, :] = 1
    points = np.zeros((t, n, 2))
    points[5] = [1., 0.]
    stop = np.zeros_like(touch, bool)
    stop[5:7, :2] = True
    commands = np.ones((t, n, 3))
    log = dict(choice=stop, asleep=np.zeros_like(stop), touch=touch, blows=touch, impacts=touch, pos=points,
               yaw=np.zeros_like(touch), command=commands, proposed=commands, cost=np.full((t, n), .003),
               end=points[-1], end_yaw=np.zeros(n), changed=np.zeros_like(stop))
    result = rest_trial.stopped(log, "choice")
    np.testing.assert_array_equal(result["touch"].sum(axis=0), [1, 0, 1])
    np.testing.assert_array_equal(result["end"][:, 0], [1., 1., 0.])
    np.testing.assert_array_equal(result["cost"][5:, :2], forage2d.LYING_DRAIN / belief_return.LIFE)
    np.testing.assert_array_equal(result["command"][5:, :2], 0.)
    assert log["touch"].sum() == 4 and not log["asleep"].any()
