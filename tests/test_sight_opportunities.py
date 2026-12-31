from types import SimpleNamespace

import numpy as np
import pytest

from robot import sight_opportunities as sight


def scene(post=(2., 0.)):
    return SimpleNamespace(initial_disc=np.array([.8, 0.]), centres=np.array([[post, [.8, 0.]]]),
                           radii=np.array([[.025, 0.]]))


def test_the_disc_can_move_into_the_blind_zone_or_behind_a_post():
    q = np.zeros((4, 27))
    q[:, 3] = 1.
    q[1, 25] = -.11
    q[2, 25:27] = -.11, .2
    q[3, 25:27] = -.8, .8
    q[3, [3, 6]] = np.sqrt(.5)
    _, place, aim, path, _, _ = sight.geometry(scene((.5, 0.)), q)
    np.testing.assert_array_equal(place, [True, False, True, True])
    np.testing.assert_array_equal(aim, [True, False, False, True])
    np.testing.assert_array_equal(path, [False, False, False, True])


def test_two_ticks_in_one_second_do_not_replace_a_missed_exposure():
    q = np.zeros((52, 27))
    q[:, 3] = 1.
    q[:, 0] = .15
    q[[0, 1, 25, 51], 0] = 0.
    d = np.array([[25., 1.], [50., 0.]])
    log = np.array([[1., 0., .7, 1.], [0., 0., .55, 0.]])
    ages = np.array([0, 5])
    _, ticks, slots = sight.windows(scene(), q, d, log, ages)
    np.testing.assert_array_equal(ticks["path"].sum(axis=1), [2, 0])
    assert not sight.pairs(slots["path"], 10)
    q[50, 0] = 0.
    _, _, slots = sight.windows(scene(), q, d, log, ages)
    assert sight.pairs(slots["path"], 10) and not sight.pairs(slots["frame"], 10)
    with pytest.raises(AssertionError):
        sight.windows(scene(), q, d, log, np.zeros(2, int))


def test_confirmation_expires_after_ten_decisions_not_at_ten():
    assert sight.pairs([1] + [0] * 9 + [1], 10)
    assert not sight.pairs([1] + [0] * 10 + [1], 10)
