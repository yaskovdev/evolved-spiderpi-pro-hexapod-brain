from types import SimpleNamespace

import numpy as np

from robot import closer_route, frozen_sweep, return_scan
from spider import forage2d, mat_slam, world2d


def observe(rule, *, early=False, lost=False, predict=None):
    slam = mat_slam.MatSlam(1, 1)
    slam.known[:] = True
    slam.mean[0, mat_slam.BASE] = 1.3
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=slam)
    obs = dict(alive=np.ones(1, bool), heading=memory.heading, pos=memory.pos, sonar_fresh=[True],
               reading=[world2d.SONAR_MAX], walls=np.full((1, 7), forage2d.WALL_REACH))
    speeds = (.188, .16, .088)
    policy = closer_route.Approach(speeds, rule) if predict is None else frozen_sweep.Finish(speeds, predict)
    commands = []
    for t in range(14):
        samples = [[0., 0., 0., world2d.SONAR_MAX]] * return_scan.RATE
        if t and policy.records[-1]["scan"][0]:
            policy.buffer.extend(samples)
        if predict is not None:
            policy.reports.extend(samples)
        if t == (5 if early else 12):
            obs["walls"][0, 2:5] = .76
        if t == 12 and lost:
            slam.known[:] = False
        out, _ = policy.decide(obs, SimpleNamespace(memory=memory), np.zeros((1, 3)), np.zeros((1, 4)))
        commands.append(out[0])
    return policy, np.array(commands)


def test_turn_and_replan_are_independent_and_the_last_frame_can_change_the_path():
    paths = {k: observe(k)[1] for k in closer_route.RULES}
    for k, actions in paths.items():
        np.testing.assert_array_equal(actions[:7], paths["pause"][:7])
        assert (actions[5:7, 1] > 0.).all()
        assert not actions[7:12, 1:].any()
        assert actions[12, 1] > 0.
        assert bool(actions[12, 2]) == (k in ("stillplan", "lookplan"))
    np.testing.assert_array_equal(paths["pause"][7:12], 0.)
    assert paths["look"][8, 0] > 0. and paths["look"][10, 0] < 0.
    np.testing.assert_array_equal(paths["look"][:12], paths["lookplan"][:12])
    np.testing.assert_array_equal(paths["pause"][:12], paths["stillplan"][:12])


def test_keep_the_route_after_a_detour_or_if_the_target_was_lost_during_the_look():
    bend, actions = observe("lookplan", early=True)
    assert bend.offset[0] and bend.interrupt is None and actions[7, 1]
    lost, _ = observe("lookplan", lost=True)
    assert lost.interrupt == 7 and lost.again is None


def test_late_gate_uses_the_last_frame_once_before_moving_and_never_without_a_target():
    for expected, forecast in (("look", [-.1, -.01, .2]), ("lookplan", [-.1, 0., .2])):
        inputs = []

        def predict(x):
            inputs.append(x)
            return np.array([forecast])

        _, actions = observe(expected, predict=predict)
        np.testing.assert_array_equal(actions, observe(expected)[1])
        x, = inputs
        assert x[0, -1] and x[0, -5] == .76
        for key in ("early", "lost"):
            _, actual = observe(expected, predict=predict, **{key: True})
            np.testing.assert_array_equal(actual, observe("look", **{key: True})[1])
        assert len(inputs) == 1
