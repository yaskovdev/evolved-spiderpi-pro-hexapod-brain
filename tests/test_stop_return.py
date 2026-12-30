import numpy as np

from spider import mat_return, stop_return


def test_relaxing_the_stop_is_local_and_does_not_redirect_the_walk():
    seeds = range(8)
    original = mat_return.attempt("memory", 1., seeds)
    relaxed = mat_return.attempt("memory", 1., seeds, local_stop=lambda vector, turn: np.ones(len(vector), bool))
    assert not relaxed["asleep"][0].any()
    for k in ("pos", "yaw", "asleep"):
        np.testing.assert_array_equal(relaxed[k], original[k])


def test_round_mat_stop_separates_range_from_wrapped_yaw():
    vectors = np.array([[0.01, 0.], [0.03, 0.04], [0.08, 0.08], [0., 0.10]])
    turns = np.array([0.3, 2 * np.pi - 0.1, 0., 0.])
    assert stop_return.rule(0.02, False)(vectors, turns).tolist() == [True, False, False, False]
    assert stop_return.rule(0.10, True)(vectors, turns).tolist() == [False, True, False, False]
    assert stop_return.rule(0.10, False)(vectors, turns).tolist() == [True, True, False, False]


def test_belly_entry_counts_a_pass_and_depends_on_yaw():
    pos = np.tile([2.77, 0.], (3, 3, 1))
    pos[2] = [2., 0.]
    yaw = np.full((3, 3), np.pi / 2)
    yaw[0, 0] = yaw[1, 1] = 0.
    assert stop_return.first_overlap(dict(pos=pos, yaw=yaw)).tolist() == [0, 1, -1]
