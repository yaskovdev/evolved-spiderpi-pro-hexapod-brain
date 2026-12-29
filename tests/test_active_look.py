import numpy as np

from robot import active_look as active


def test_direction_depends_on_disagreement_not_the_label_or_unseen_measurements():
    old = np.full((3, 3), 2.)
    new = np.array([[1., 1., 1.7], [2., np.nan, 3.], [1.5, 1.8, 1.9]])
    coin = np.array([2, 1, 2])
    choices = active.directions((old, new), coin)
    np.testing.assert_array_equal(choices["best"], [0, 2, 0])
    np.testing.assert_array_equal(choices["turn"], [1, 2, 1])
    np.testing.assert_array_equal(choices["turn"], active.directions((new, old), coin)["turn"])
    np.testing.assert_array_equal(active.cost(coin), active.cost(choices["turn"]))
    echoed = np.array([[1., 2., 1.7], [2., 2., 3.], [1.5, 4., 2.]])
    _, answer, _ = active.observe((old, new), echoed, choices["turn"])
    np.testing.assert_array_equal(answer, ["old", "new", "open"])
    np.testing.assert_array_equal(active.observe((old, new), echoed, choices["none"])[1], ["open"] * 3)
