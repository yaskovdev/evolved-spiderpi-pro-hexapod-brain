import math

import mujoco
import numpy as np
import pytest

from robot import body_camera, camera_replay, mat_detector, settle_trial
from robot.floor_replay import live_brain
from spider import forage2d, model


def test_mounted_eye_looks_forward_and_maps_left_to_smaller_columns():
    spec = mujoco.MjSpec.from_string(model.build_xml())
    body_camera.mount(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[2] = model.STAND_HEIGHT
    mujoco.mj_forward(m, d)
    x, y = .82, .22
    right, up, back = (np.array([x + forage2d.CAMERA_X, y, 0.]) - d.cam_xpos[0]) @ d.cam_xmat[0].reshape(3, 3)
    assert back < 0 and right < 0
    focal = mat_detector.CY / math.tan(math.radians(m.cam_fovy[0]) / 2)
    uv = [mat_detector.CX - focal * right / back, mat_detector.CY + focal * up / back]
    expected = mat_detector.ground_to_image(x, y, live_brain.CAMERA_HEIGHT, math.radians(live_brain.CAMERA_PITCH))
    np.testing.assert_allclose(uv, expected)


def test_match_only_changes_planar_pose_and_does_not_use_a_later_gait_tick():
    times = np.array([0., .04, .08])
    assert body_camera.exposure(times, .079) == body_camera.exposure(times, .04) == 1
    with pytest.raises(ValueError):
        body_camera.exposure(times, -.001)
    q = np.zeros(27)
    q[2:7] = [.11, math.cos(.13), 0., math.sin(.13), 0.]
    q[7:] = np.arange(20)
    before = q.copy()
    replay = camera_replay.at_fix(q, np.array([1., 2., -95.]), np.array([.1, .2]))
    np.testing.assert_array_equal(before, q)
    np.testing.assert_allclose(replay[:3], [.9, 1.8, .11])
    np.testing.assert_array_equal(replay[7:25], q[7:25])
    assert settle_trial.heading(replay) == pytest.approx(-95.)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, replay[3:7])
    assert matrix[6] == pytest.approx(-math.sin(.26))
    assert not replay[25:].any()


def test_persistence_needs_adjacent_views_in_the_same_sector_and_a_miss_is_not_a_late_hit():
    walls = np.array([[.4, 2.], [.5, .5], [2., .5], [.5, .5], [.5, .6]])
    pairs = camera_replay.near_pairs(walls, np.array([True, True, False, True, True]))
    np.testing.assert_array_equal(pairs, [[1, 0], [0, 0], [0, 0], [1, 1]])
    assert not camera_replay.last_matches([0, 0], [1, 0])
    assert not camera_replay.last_matches([1, 0, 0], [1, 0, 1])
    assert camera_replay.last_matches([0, 0], [0, 0])
