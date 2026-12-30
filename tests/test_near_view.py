import math

import numpy as np

from robot import slip_report
from robot.mat_detector import ground_to_image, image_to_ground
from spider import slip_return
from spider.landing import overlap
from spider.near_view import DOWN, HEIGHT, Trial, tilted


def test_down_look_loses_the_far_floor_and_the_claws_still_hide_the_nearest_part():
    distance = np.array([0.16, 0.36, 0.65, 1.3])
    visible = np.ones(4, bool)
    view = visible.copy(), np.zeros(4), distance.copy(), np.zeros(4, int)
    seen, _, measured, _ = tilted(view, visible, DOWN)
    assert seen.tolist() == [False, True, True, False]
    np.testing.assert_allclose(measured[seen], distance[seen])
    pitch = math.radians(19)
    uv = ground_to_image(0.55, -0.15, HEIGHT, pitch)
    np.testing.assert_allclose(image_to_ground(*uv, HEIGHT, pitch), [0.55, -0.15])
    assert np.isnan(image_to_ground(300, 10, HEIGHT, pitch)).all()


def test_two_paid_decisions_one_tilt_and_no_pause_for_a_memory_alone():
    trial = Trial(2, "D", False)
    target = np.array([[0.78, 0.], [0.78, 0.]])
    for t in range(3):
        command = np.ones((2, 4))
        trial.act(t, np.array([False, True]), target, command)
        assert command[0, 1] == 1.
        assert command[1, 1] == int(t == 2)
        assert trial.down(t).tolist() == [False, t == 2]


def test_same_tilt_with_old_blind_limit_and_pitch_errors_of_both_signs():
    def look(arm):
        trial = Trial(3, arm, False)
        trial.start[:] = 0
        distance = np.array([0.4, 0.65, 1.2])
        visible = distance >= trial.near(2)[:, 0]
        return trial.view(2, (visible, np.zeros(3), distance, np.zeros(3, int)))

    assert look("C")[0].tolist() == [False, True, False]
    assert look("D")[0].tolist() == [True, True, False]
    assert look("D45")[2][0] < 0.4 < look("D55")[2][0]


def test_finish_keeps_the_measured_point_past_expiry_and_counts_only_the_two_stationary_looks():
    for arm, expected in (("P", 0.80), ("M", 0.85)):
        trial = Trial(1, arm, False)
        for t, distance in ((0, 0.7), (1, 0.725), (2, 0.825), (15, 1.2)):
            pos = np.array([[0.4 if t == 15 else 0., 0.]])
            target, use = trial.finish(t, pos, np.zeros(1), np.array([True]), np.zeros(1), np.array([distance]),
                                       np.array([[0.80, 0.]]) if t == 0 else np.full((1, 2), np.nan),
                                       np.array([t == 0]))
            trial.act(t, use, target, np.ones((1, 4)))
        assert use[0]
        np.testing.assert_allclose(target, [[expected - 0.4, 0.]])


def test_slip_counts_attempted_distance_only_once_and_preserves_direction():
    trial = Trial(1, "L", True)
    pos = np.array([[0., 0.]])
    for _ in range(3):
        before = pos.copy()
        pos += [0., 0.16]
        trial.slide(before, pos, [[0., 0.60]])
    np.testing.assert_allclose(pos, [[0., 0.22]])


def test_late_patch_spares_the_approach_and_a_longer_patch_cannot_lose_more_than_its_budget():
    for name, first, total in (("late", 0., 0.26), ("long", 0.13, 0.572)):
        trial = Trial(1, "L", True)
        trial.set_patch(*slip_return.PATCHES[name])
        before = np.array([[0.5, 0.]])
        pos = before - [0.2, 0.]
        trial.slide(before, pos, np.zeros(2))
        np.testing.assert_allclose(trial.lost, [first])
        before = np.array([[0.3, 0.]])
        pos = before + [0., 1.]
        trial.slide(before, pos, np.zeros(2))
        np.testing.assert_allclose(trial.lost, [total])
        np.testing.assert_allclose(pos, [[0.3, 1 - total + first]])


def test_loss_during_a_step_belongs_after_the_image_that_started_it():
    down = np.array([[True, True, False], [True, False, False], [True, False, False]])
    seen = np.array([[True, True, False], [True, False, True], [False, True, True]])
    time = np.broadcast_to(np.arange(3)[:, None], down.shape)
    last, before = slip_return.lost_at_reading(dict(time=time, seen=seen, down=down, loss=0.05 * (1 + time)))
    assert last.tolist() == [1, 0, -1]
    np.testing.assert_allclose(before, [0.05, 0., 0.])


def test_restart_includes_the_new_command_but_not_the_contact_it_causes():
    old = {k: np.zeros((3, 4)) for k in ("pos", "yaw", "seen", "use", "target", "walls", "echo", "down",
                                          "asleep", "held", "changed", "cost", "push", "blows")}
    old["time"] = np.broadcast_to(np.arange(3)[:, None], (3, 4))
    old["command"] = np.zeros((3, 4, 3))
    old["walls"][0] = np.nan
    new = {k: a.copy() for k, a in old.items()}
    new["command"][1, 0, 1] = 0.5
    new["push"][1, 1:] = 0.3
    new["target"][2, 3] = 0.2
    assert slip_report.matching_prefix(old, new, np.array([1, 1, 2, 1])).tolist() == [False, True, False, True]


def test_contact_uses_the_belly_not_the_span_of_the_legs_or_a_circumscribed_circle():
    assert overlap([0.23, 0.]) > 0.
    assert overlap([0., 0.23]) < 0.
    assert overlap([0.21, 0.17]) < 0.
