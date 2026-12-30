from types import SimpleNamespace

import numpy as np
import pytest

from robot import persistence_report, return_body, view_persistence as p
from spider import forage2d, mat_slam


def test_only_an_eligible_neighbour_can_supply_a_raw_detection():
    view = p.Detector(1, "view")
    assert view.sample(True, 0., 1., 1., 0.)
    assert not view.sample(False, 0., 1., 1., 0.)
    assert view.sample(True, 0., 1., 0., .89)
    assert not view.sample(True, np.radians(28), 1., 0., 0.)
    assert view.sample(True, 0., 1., 0., .89)
    assert not view.sample(True, 0., 1.31, 0., 0.)
    assert not view.sample(True, 0., 1., 0., .91)
    assert not view.sample(True, 0., 1., 1., 0.)  # latest wins a distance tie


def test_changing_angle_or_range_changes_the_closest_view_but_not_the_scene():
    def trial(model, coin):
        sensor = p.Detector(1, model)
        sensor.sample(True, 0., 1., 0., 0.)
        return sensor.sample(True, np.radians(8.4), 1.12, 1., coin)

    assert trial("independent", 0.)
    assert not trial("view", .44)
    assert trial("view", .46)
    assert not trial("scene", .46)


def test_independent_reproduces_the_original_camera_and_random_clock(monkeypatch):
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", np.pi)
    monkeypatch.setattr(forage2d, "MISS", .45)
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., .08))
    a, b = [return_body.Room(dict(dx=1., dy=0., heading=0.), 320007, "clear", "ordinary") for _ in range(2)]
    b.mat_camera = p.Detector(320007, "independent")
    for t in range(10):
        a.body.heading[:] = b.body.heading[:] = np.pi if t % 3 == 0 else .1
        for x, y in zip(a.sight(t), b.sight(t), strict=True):
            np.testing.assert_array_equal(x, y)
    assert a.rng.random() == b.rng.random()
    assert b.mat_camera.eligible == [1, 2, 4, 5, 7, 8]


def test_hold_only_changes_the_turn_on_a_new_sighting_during_search():
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=mat_slam.MatSlam(1, 1))
    teacher = SimpleNamespace(memory=memory)
    rule = p.Hold("spinhold", (.188, .16, .088))

    def step(seen):
        o = dict(alive=np.ones(1, bool), heading=memory.heading, pos=memory.pos, walls=np.ones((1, 7)),
                 sonar_fresh=[True], reading=[2.], seen=[seen])
        return rule.decide(o, teacher, np.zeros((1, 3)), np.array([[.1, .3, 0., 0.]]))[0][0]

    for _ in range(3):
        step(False)
    turn = step(False)
    assert turn[0] > 0. and not turn[1:].any()
    np.testing.assert_array_equal(step(True), np.zeros(3))
    np.testing.assert_array_equal(step(False), turn)
    memory.mat_slam.known[:] = True
    memory.mat_slam.mean[0, mat_slam.BASE:mat_slam.BASE + 2] = .9, .3
    assert step(True)[0] > 0. and rule.records[-1]["scan"][0]


def test_change_of_motion_requires_an_earlier_change_in_disc_report_only():
    a = dict(q=np.zeros((51, 27)), signal=np.zeros((11, 6)), decision=np.zeros((2, 18)),
             detection=np.zeros((2, 9)), action=np.zeros((50, 4)))
    a["decision"][:, 0] = 0, 25
    b = {k: v.copy() for k, v in a.items()}
    b["action"][25, 0] = 1.
    with pytest.raises(ValueError, match="without a changed disc"):
        persistence_report.prefix(a, b)
    b["decision"][1, 1] = 1.
    b["signal"][6, 3] = .30
    assert persistence_report.prefix(a, b) == (25, 25)
    b["decision"][1, 4] = .60
    with pytest.raises(AssertionError):
        persistence_report.prefix(a, b)
