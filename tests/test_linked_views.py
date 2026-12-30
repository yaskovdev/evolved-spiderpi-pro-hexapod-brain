from types import SimpleNamespace

import numpy as np
import pytest

from robot import linked_trial, linked_views, view_persistence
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


@pytest.mark.parametrize("first", [True, False])
def test_a_real_frame_can_supply_a_miss_or_a_hit_but_cannot_override_occlusion(first):
    camera = view_persistence.Detector(342, "view")
    camera.prime(.1, 1., first)
    assert not camera.sample(False, .1, 1., 1., 0.)
    assert camera.sample(True, .1, 1., float(not first), .5) == first
    assert camera.log[-1][5] == view_persistence.INITIAL
    assert camera.sample(True, .1, 1., float(not first), .5) == first
    assert camera.log[-1][5] == 1
    assert camera.sample(True, .1, 1.4, float(not first), 0.) != first
    assert camera.sample(True, .1, 1., float(not first), .95) != first
    with pytest.raises(ValueError):
        camera.prime(0., 1., False)


@pytest.mark.parametrize("visible", [True, False])
def test_rejected_initial_depth_primes_only_the_raw_detector_and_only_in_view(monkeypatch, visible):
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., .08))
    monkeypatch.setattr(forage2d, "camera", lambda *args: ([visible], [.1], [1.], [0]))
    camera = view_persistence.Detector(344, "view")
    room = SimpleNamespace(body=None, disc=np.zeros((1, 2)), mat_camera=camera)
    reporter = linked_trial.linked(room, dict(seen=[False]), raw=True, model="nearby")
    assert not reporter.points
    assert camera.sample(True, .1, 1., 0., .5) == visible
