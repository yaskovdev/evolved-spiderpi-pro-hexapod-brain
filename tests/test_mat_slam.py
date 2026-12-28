import math
import types

import numpy as np

from spider import forage2d, mat_slam


def memory(n=1, limit=4):
    return types.SimpleNamespace(food=np.zeros((n, limit, 3)), known=np.zeros((n, limit), bool))


def look(slam, mem, told, true, heading, plate, time, k=0):
    """One decision of a robot told it is at told (truly at true) seeing plate k at plate."""
    eye = np.asarray(true, float) + forage2d.CAMERA_X * np.array([math.cos(heading), math.sin(heading)])
    d = np.asarray(plate, float) - eye
    o = dict(time=time, pos=np.array([told], float), heading=np.array([heading]), which=np.array([k]),
             bearing=np.array([math.atan2(d[1], d[0]) - heading]), distance=np.array([np.linalg.norm(d)]))
    return slam(o, mem, np.array([math.radians(1.0)]))


def test_plates_seen_again_pull_a_slid_position_back():
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    ahead, left = (0.8, 0.0), (0.0, 0.8)
    for t in range(5):
        look(slam, mem, (0, 0), (0, 0), 0.0, ahead, -2.0 * t)
        look(slam, mem, (0, 0), (0, 0), math.pi / 2, left, 1.0 - 2.0 * t, k=1)
    # A walk of 5 m out and back, told 0.2 m to the side of where it came back to.
    o = dict(time=9.0, pos=np.array([[2.5, 0.1]]), heading=np.array([0.0]), which=np.array([-1]))
    slam(o, mem, np.array([math.radians(1.0)]))
    for t in range(4):
        look(slam, mem, (0.0, 0.2), (0.0, 0.0), 0.0, ahead, 10.0 + 2 * t)
        out = look(slam, mem, (0.0, 0.2), (0.0, 0.0), math.pi / 2, left, 11.0 + 2 * t, k=1)
    assert np.linalg.norm(out["pos"][0]) < 0.05
    assert np.linalg.norm(slam.mean[0, 3:5] - ahead) < 0.05 and np.linalg.norm(slam.mean[0, 5:7] - left) < 0.05
    assert slam.moved[0] == 0


def test_a_sighting_far_off_is_refused_and_three_far_off_take_the_mat_for_moved():
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    for t in range(5):
        look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 0.0), float(t))
    before = slam.mean[0, :2].copy()
    out = look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 2.5), 5.0)
    assert out["which"][0] == -1 and slam.refused[0] == 1
    assert np.allclose(slam.mean[0, :2], before)
    look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 2.5), 6.0)
    out = look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 2.5), 7.0)
    assert out["which"][0] == 0
    assert np.linalg.norm(slam.mean[0, 3:5] - (1.0, 2.5)) < 0.05 and slam.moved[0] == 1


def test_plates_far_off_after_a_stall_mend_the_position_as_lost():
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    ahead, left = (0.8, 0.0), (0.0, 0.8)
    for t in range(5):
        look(slam, mem, (0, 0), (0, 0), 0.0, ahead, 2.0 * t)
        look(slam, mem, (0, 0), (0, 0), math.pi / 2, left, 1.0 + 2.0 * t, k=1)
    # A stall the odometry took for a walk of 0.5 m.
    for t in range(4):
        look(slam, mem, (0.5, 0.0), (0.0, 0.0), 0.0, ahead, 10.0 + 2 * t)
        out = look(slam, mem, (0.5, 0.0), (0.0, 0.0), math.pi / 2, left, 11.0 + 2 * t, k=1)
    assert np.linalg.norm(out["pos"][0]) < 0.05
    assert np.linalg.norm(slam.mean[0, 3:5] - ahead) < 0.05 and np.linalg.norm(slam.mean[0, 5:7] - left) < 0.05
    assert slam.moved[0] == 0
