from types import SimpleNamespace

import numpy as np
import pytest

from robot import return_scan, staged_trial as trial
from spider import forage2d, landing, mat_slam, world2d


def test_reversing_the_robot_or_shifting_the_far_row_does_not_redraw_the_scene():
    for seed in range(trial.FIRST, trial.FIRST + trial.COUNT):
        start, posts, mask, ghost = trial.draw(seed, "ahead-bench")
        for facing in trial.FACING:
            for layout in trial.LAYOUTS:
                other, row, masked, wall = trial.draw(seed, f"{facing}-{layout}")
                np.testing.assert_array_equal(masked, mask)
                angle = (80, -80, 150, -150)[seed % 4] if facing == "away" else 0
                assert other["heading"] == start["heading"] + angle and other["dx"] == start["dx"]
                assert wall == ghost and row[:2] == posts[:2]
                np.testing.assert_array_equal(np.array(row)[:, 0], np.array(posts)[:, 0])
                assert abs(row[2][0] - row[0][0]) <= .06
                assert (row[0][1] * row[2][1] > 0) == (layout == "bench")
                assert np.min(np.linalg.norm(np.array(row) - [other["dx"], 0.], axis=1)) > landing.DISC + .025
    with pytest.raises(ValueError):
        trial.draw(trial.FIRST - 1, "ahead-bench")


def test_search_does_not_supply_a_goal_and_joint_changes_only_the_second_waypoint():
    slam = mat_slam.MatSlam(1, 1)
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=slam)
    teacher = SimpleNamespace(memory=memory)
    o = dict(alive=np.ones(1, bool), heading=memory.heading, pos=memory.pos, sonar_fresh=[True],
             reading=[world2d.SONAR_MAX], seen=[False], bearing=[0.], distance=[0.],
             walls=np.full((1, 7), forage2d.WALL_REACH))
    rules = [trial.policy(arm, (1., 1., 1.)) for arm in ("seek", "joint")]

    def decide():
        return np.array([s.decide(o, teacher, np.zeros((1, 3)), np.array([[.1, .3, .2, 0.]]))[0][0]
                         for s in rules])

    for _ in range(4):
        actions = decide()
        np.testing.assert_array_equal(*actions)
        assert not actions[:, 1:].any()
    assert actions[0, 0] > 0. and not slam.known.any()
    slam.known[:] = True
    slam.mean[0, mat_slam.BASE] = 1.30
    for _ in return_scan.LOOKS:
        np.testing.assert_array_equal(*decide())
        assert all(s.records[-1]["scan"][0] for s in rules)
    for s in rules:
        s.buffer.extend([[0., 0., 0., world2d.SONAR_MAX]] * return_scan.BLOCK)
    o["walls"][0, 2:5] = .76
    np.testing.assert_array_equal(*decide())
    first = rules[0].offset[0]
    assert first and first == rules[1].offset[0]
    slam.mean[0, mat_slam.BASE:mat_slam.BASE + 2] = .75 * 1.30, -first
    seek, joint = decide()
    assert seek[2] == 0. and joint[2] * first < 0.
