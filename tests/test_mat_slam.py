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
    assert np.linalg.norm(slam.mark(0, 0) - ahead) < 0.05 and np.linalg.norm(slam.mark(0, 1) - left) < 0.05
    assert slam.moved[0] == 0


def test_a_sighting_far_off_is_refused_and_a_mat_moved_beyond_merge_is_mapped_anew():
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    for t in range(5):
        look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 0.0), float(t))
    before = slam.mean[0, :2].copy()
    out = look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 0.5), 5.0)
    assert out["which"][0] == -1 and slam.refused[0] == 1
    assert np.allclose(slam.mean[0, :2], before)
    # Moved farther than MERGE, the mat is another one to the filter (it cannot tell a mat moved from one more).
    for t in range(2):
        out = look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 1.0), 6.0 + t)
    assert out["which"][0] == 1 and np.linalg.norm(slam.mark(0, 1) - (1.0, 1.0)) < 0.05
    assert np.linalg.norm(slam.mark(0, 0) - (1.0, 0.0)) < 0.05 and np.allclose(slam.mean[0, :2], before)


def test_the_filter_maps_a_mat_once_seen_in_confirm_decisions_whatever_the_world_calls_it():
    # exp264: the camera sees a disc, not its name. A lone sighting maps nothing, and is forgotten after EXPIRE s; two
    # within it map the filter's first free mark, and one beyond MERGE of it is another mat.
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    assert look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 0.0), 0.0, k=3)["which"][0] == -1
    assert not slam.known.any() and len(slam.pending(0)) == 1
    assert look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 0.0), 1.0 + mat_slam.EXPIRE, k=3)["which"][0] == -1
    assert not slam.known.any()
    assert look(slam, mem, (0, 0), (0, 0), 0.0, (1.1, 0.0), 2.0 + mat_slam.EXPIRE, k=3)["which"][0] == 0
    assert slam.known[0].tolist() == [True, False, False, False] and slam.pending(0) == []
    for t in range(2):
        out = look(slam, mem, (0, 0), (0, 0), 0.0, (1.0, 1.0), 20.0 + t, k=0)
    assert out["which"][0] == 1 and np.linalg.norm(slam.mark(0, 1) - (1.0, 1.0)) < 0.1
    assert slam.tentative[0] == 3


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
    assert np.linalg.norm(slam.mark(0, 0) - ahead) < 0.05 and np.linalg.norm(slam.mark(0, 1) - left) < 0.05
    assert slam.moved[0] == 0


def test_a_distant_revisit_needs_two_decisions_even_when_one_look_can_start_a_mark():
    slam, mem = mat_slam.MatSlam(1, 4, revisit=True, confirm=1), memory()
    look(slam, mem, (0, 0), (0, 0), 0.0, (1, 0), 0.0)
    slam.p[0, 0, 0] += 0.4 ** 2  # a slide after the first sighting
    o = dict(time=1.0, pos=np.array([[1., 0.]]), heading=np.zeros(1), which=np.array([3]),
             bearing=np.zeros(1), distance=np.array([1.0 - forage2d.CAMERA_X]))
    out = slam(dict(o, mat_which=o["which"], mat_bearing=o["bearing"], mat_distance=o["distance"]), mem)
    assert out["which"][0] == out["mat_which"][0] == -1
    assert out["pos"][0, 0] == 1.0
    out = slam(dict(o, time=2.0), mem)
    assert out["which"][0] == 0 and out["pos"][0, 0] < 0.15
    assert slam.known.sum() == 1


def test_revisit_does_not_merge_a_distant_mat_when_the_robot_knows_its_place():
    slam, mem = mat_slam.MatSlam(1, 4, revisit=True, confirm=1), memory()
    for t, y in enumerate((0.0, 1.0)):
        out = look(slam, mem, (0, 0), (0, 0), 0.0, (1, y), float(t))
        assert out["which"][0] == t
    assert np.allclose(slam.mark(0, 0), (1, 0)) and np.allclose(slam.mark(0, 1), (1, 1))


def test_two_compatible_old_marks_defer_the_match_and_an_expired_look_cannot_confirm():
    slam, mem = mat_slam.MatSlam(1, 4, revisit=True, confirm=1), memory()
    for t, y in enumerate((-1., 1.)):
        look(slam, mem, (0, 0), (0, 0), 0.0, (1, y), float(t))
    slam.p[0, 1, 1] += 0.4 ** 2
    for t in (2., 3.):
        out = look(slam, mem, (0, 0), (0, 0), 0.0, (1, 0), t)
        assert out["which"][0] == -1 and slam.known.sum() == 2
    out = look(slam, mem, (0, 0), (0, 0), 0.0, (1, 2), 5.)
    assert out["which"][0] == -1
    out = look(slam, mem, (0, 0), (0, 0), 0.0, (1, 2), 6. + mat_slam.EXPIRE)
    assert out["which"][0] == -1


def test_a_revisit_must_fit_the_first_look_as_well_as_the_last():
    slam, mem = mat_slam.MatSlam(1, 4, revisit=True), memory()
    for t in (0., 1.):
        look(slam, mem, (0, 0), (0, 0), 0.0, (1, 0), t)
    slam.p[0, 1, 1] += 0.25 ** 2
    for t, y in enumerate((1.4, 0.85), 2):
        out = look(slam, mem, (0, 0), (0, 0), 0.0, (1, y), float(t))
    assert out["which"][0] == 1 and slam.known.sum() == 2
    assert np.allclose(out["pos"], 0.)


def test_a_step_told_too_long_is_learnt_from_a_plate_seen_near_and_far():
    # The camera reads true distances, the steps are told 10 % long: the same plate seen from 0.8 and from 2.0 m
    # further tells the scale.
    slam, mem = mat_slam.MatSlam(1, 4), memory()
    t = 0.0
    for _ in range(12):
        for x in (0.0, 2.0):
            for _ in range(3):
                out = look(slam, mem, (1.1 * x, 0.0), (x, 0.0), 0.0, (2.8, 0.0), t)
                t += 1.0
    assert abs(slam.mean[0, 3] - (1 / 1.1 - 1)) < 0.02
    assert np.linalg.norm(out["pos"][0] - (2.0, 0.0)) < 0.05
