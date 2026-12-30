import numpy as np

from robot import approach_replay, sonar_approach as approach
from spider import world2d


def test_slowdown_uses_the_start_of_the_first_intersecting_interval():
    # At 0.4 m the centre site needs 0.21 m travel. With 0.2 m/s it first enters on step eleven.
    speeds = (.2, .16, .1)
    command = (0., 1., 0.)
    assert approach.fraction(command, .4, speeds=speeds) == .5
    assert approach.fraction(command, .4, 1, speeds) == 1.
    assert approach.fraction((0., .5, 0.), .4, speeds=speeds) == 1.
    assert approach.fraction((0., -1., 0.), .4, speeds=speeds) == 1.
    assert approach.fraction(command, .1) == 0.


def test_no_echo_has_no_effect_and_standing_does_not_count_as_intervening():
    for echo in (np.nan, 0., -1., world2d.SONAR_MAX):
        assert approach.fraction((0., 1., 0.), echo) == 1.
    assert approach.fraction((0., 0., 0.), .1) == 1.


def test_a_tangent_echo_is_not_inside_the_circle():
    assert approach.fraction((0., 1., 0.), .378, 1) == 1.
    assert approach.fraction((0., 1., 0.), .378) == .5
    for distance, fraction in ((.378, 1.), (.377, .95)):
        command = (0., .5, 0.)
        assert approach.fraction(command, distance) == fraction
        assert approach_replay.reference(command, distance, 2, approach.SPEEDS) == fraction


def test_a_turn_moves_the_translation_and_mirroring_it_gives_the_same_projection():
    command = np.array([1., 1., .4])
    assert approach.fraction(command, .55) == approach.fraction(command * [-1, 1, -1], .55)
    assert approach.fraction(command, .55) > approach.fraction((0., 1., 0.), .55)
