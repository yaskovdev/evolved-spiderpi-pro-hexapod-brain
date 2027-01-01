from types import SimpleNamespace

import numpy as np
import pytest

from robot import search_trial, target_search as search
from spider import forage2d, mat_slam, sonar_route


def test_view_uses_lens_offset_and_forward_near_limit():
    points = np.array([[.69, 0.], [.71, 0.], [.69, .3], [.9, .7], [.91, .4], [2.11, 0.]])
    visible, angles, distances = search.view(points, 0.)
    np.testing.assert_array_equal(visible, [False, True, False, False, True, False])
    np.testing.assert_array_equal(visible, [forage2d.in_mat_sight(b, d) for b, d in zip(angles, distances)])


def test_blank_updates_only_the_viewed_mass_once_per_heading_even_after_a_revolution():
    pos = np.array([.4, -.3])
    rule = search.Belief(True)
    assert rule.observe(0, pos, 1., False, 0., 0.)
    weights = rule.log_weight.copy()
    assert rule.choose(0)[0] == np.radians(28.)
    assert not rule.observe(1, pos, 1. + 2 * np.pi, False, 0., 0.)
    np.testing.assert_array_equal(weights, rule.log_weight)
    assert rule.observe(2, pos, 1. + np.pi, False, 0., 0.)
    assert not rule.observe(3, pos, 1. - np.pi, False, 0., 0.)
    assert np.all(rule.log_weight[weights < 0] == weights[weights < 0])
    no_miss = search.Belief(False)
    no_miss.observe(0, pos, 1., False, 0., 0.)
    assert no_miss.choose(0)[0] == 0.


def test_tentative_target_follows_odometry_and_switches_back_to_information_after_expiry():
    rule = search.Belief(False)
    rule.observe(0, np.zeros(2), np.pi / 2, True, 0., 1.05)
    rule.observe(1, np.array([0., .10]), np.pi / 2 + .8, False, 0., 0.)
    angle, probabilities = rule.choose(10)
    assert angle < 0. and probabilities.max() > .5 and probabilities[0] < .1
    np.testing.assert_allclose(rule.choose(11)[1], search.information(probabilities / search.DETECT), atol=1e-12)
    np.testing.assert_allclose(search.CENTRES[np.argmax(rule.log_weight)], [1.15, 0.])


@pytest.mark.parametrize("pos,yaw", [(np.array([2., 0.]), 0.), (np.zeros(2), np.pi)])
def test_incompatible_sighting_neither_erases_the_grid_nor_refreshes_the_last_fix(pos, yaw):
    rule = search.Belief(True)
    rule.observe(0, np.zeros(2), 0., True, 0., 1.05)
    prior = rule.log_weight.copy()
    assert not rule.observe(11, pos, yaw, True, 0., 1.05)
    np.testing.assert_array_equal(rule.log_weight, prior)
    assert rule.last == 0 and rule.unsupported == [11] and not rule.blank
    assert np.isfinite(rule.choose(11)[1]).all()
    rule.observe(12, np.zeros(2), 0., True, .1, 1.13)
    assert rule.last == 12 and not np.array_equal(prior, rule.log_weight)
    with pytest.raises(ValueError, match="invalid sighting"):
        rule.observe(13, pos, yaw, True, np.nan, 1.05)


def test_waits_for_a_translation_then_releases_on_the_actual_mark():
    slam = mat_slam.MatSlam(1, 1)
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=slam)
    teacher = SimpleNamespace(memory=memory)
    o = dict(alive=np.ones(1, bool), heading=memory.heading, pos=memory.pos, walls=np.ones((1, 7)),
             sonar_fresh=[True], reading=[2.], seen=[False], bearing=[0.], distance=[0.])
    rule = search.Scan("spin", (.188, .16, .088))
    previous = np.zeros((1, 3))

    def decide(action):
        return rule.decide(o, teacher, previous, np.array([action]))[0][0]

    for _ in range(3):
        np.testing.assert_array_equal(decide([0., .5, 0., 0.]), np.zeros(3))
    np.testing.assert_array_equal(decide([-.6, 0., 0., 0.]), [-.6, 0., 0.])
    assert rule.trigger is None
    np.testing.assert_array_equal(decide([0., 0., -.2, 0.]), [sonar_route.turn(np.radians(28.)), 0., 0.])
    assert rule.trigger == 4 and not slam.known.any()
    slam.known[:] = True
    slam.mean[0, mat_slam.BASE] = 1.
    np.testing.assert_array_equal(decide([0., .5, 0., 0.]), np.zeros(3))
    assert rule.records[-1]["scan"][0]


def test_preconfirmation_contacts_include_forced_lowering_only_when_there_is_no_mark():
    track = dict(action=np.zeros((50, 4)), decision=np.zeros((2, 18)), touch=np.zeros(1500))
    track["decision"][:, 0] = 0, 25
    track["decision"][:, 11] = np.inf
    track["touch"][1200] = 1
    assert search_trial.events(track, 0)["touched_before"]
    track["decision"][1, 11] = .8
    track["touch"][500] = 1
    assert not search_trial.events(track, 0)["touched_before"]
    track["touch"][499] = 1
    assert search_trial.events(track, 0)["touched_before"]
