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


class WalkThenStop:
    """Walks straight on till it touches something; then it lies down there (asks to sleep), or presses on."""
    copies = 1

    def __init__(self, lie):
        self.lie, self.stopped = lie, None

    def __call__(self, o):
        n = len(o["pos"])
        self.stopped = o["bumped"] if self.stopped is None else self.stopped | o["bumped"]
        lying = self.stopped & self.lie
        return np.stack([np.zeros(n), (~lying).astype(float), np.zeros(n), np.where(lying, 1.0, -1.0)], axis=1)


def test_touching_while_up_and_awake_is_counted_apart():
    # The world audit (experiment 129): lying, its servos released, the robot rubs nothing, so contact_awake counts
    # only the touching up and awake; contact, all of it, asleep too, as the score has charged it.
    counted = {}
    for lie in (True, False):
        stats = {}
        forage2d.run(None, 0, [2000001, 2000002], agent=WalkThenStop(lie), sleep=True, pad=0.15, seconds=120.0,
                     life=600.0, margin=0.06, stats=stats)
        counted[lie] = stats["contact"].ravel(), stats["contact_awake"].ravel()
    contact, awake = counted[True]
    assert (contact > 60).all() and (awake < 2).all()
    contact, awake = counted[False]
    assert (contact > 60).all() and (awake == contact).all()
