"""forage2d's helpers that read run's record."""
import numpy as np

from spider import forage2d


def test_chargers_eaten_counts_different_chargers():
    steps = 4
    tags = np.tile(np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]), (3, steps, 1, 1))
    pos = np.array([[[0.1, 0.0]] * 4,
                    [[0.1, 0.0], [2.0, 0.0], [5.1, 0.0], [5.1, 0.0]],
                    [[0.0, 2.0]] * 4])
    ate = np.zeros((3, steps), bool)
    ate[0, [0, 2]] = True  # the same charger twice: it went dark under the robot and lit again
    ate[1, [0, 2]] = True
    track = {"tags": tags, "pos": pos, "ate": ate}
    assert forage2d.chargers_eaten(track).tolist() == [1, 2, 0]
