from collections import defaultdict

import numpy as np

from robot import chair_report


def test_opposite_changes_on_the_two_sides_are_not_independent_walks():
    weights = chair_report.bootstrap(range(8))
    total = defaultdict(list)

    def walk(clean):
        return dict(clean=clean, any_clean=clean, any_load=clean, hit=clean, touch=1 - clean,
                    physical=str(clean), contact_s=.5 * (1 - clean), stop="rest")

    left = [walk(i % 2) for i in range(8)]
    right = left[::-1]
    chair_report.contrast(total, {}, left + right, right + left, weights)
    clean = next(r for r in total["intervals"] if r["metric"] == "clean")
    assert clean["low"] == clean["high"] == 0
    assert total["transitions"][0]["clean_to_touch"] == 8
    assert not chair_report.sides(left, right).any()
    np.testing.assert_array_equal(chair_report.sides(left, left).sum(axis=0), [4, 4])
    delta = np.array([[-1 if i % 2 else 1] for i in range(8)])
    by_facing, = chair_report.intervals({}, ("touch",), delta, weights)
    assert by_facing["low"] == by_facing["high"] == 0
