import numpy as np
import pytest

from robot import linked_views
from spider import forage2d


def test_next_raw_detection_uses_the_previous_raw_outcome_not_the_measured_distance_gate():
    hit = dict(angle=0., distance=2.4, score=3.)
    miss = dict(angle="")
    poses = np.zeros((2, 3))
    disc = np.array([1. + forage2d.CAMERA_X, 0.])

    def score(first):
        return linked_views.transition("step", "", "", "", [first, hit], poses, disc)

    r = score(hit)
    assert r["first"] == r["second"] == 1
    assert r["view"] == pytest.approx(.955)
    assert score(miss)["view"] == pytest.approx(.055)
    poses[1, 0] = .31
    assert score(miss)["view"] == .55 and score(miss)["scene"] == pytest.approx(.055)
    poses[1, 0] = .41
    assert score(hit)["reason"] == "out_of_field"
