import math

import cv2
import numpy as np

from robot import lie_check as check


def test_a_shared_shift_and_rotation_cancel_in_the_body_frame():
    mean = np.array([3., 4., 0., 0., 3., 5.])
    # One metre of common drift in x, a shared yaw error about the body, and 5 cm of independent error in y.
    modes = np.array([[1., 0., 0., 0., 1., 0.], [0., 0., 0.2, 0., -0.2, 0.], [0., 0., 0., 0., 0., 0.05]])
    cov = modes.T @ modes
    v, p = check.relative(mean, cov, math.pi / 2, 0)
    _, broken = check.relative(mean, cov, math.pi / 2, 0, independent=True)
    np.testing.assert_allclose(v, [1., 0.], atol=1e-12)
    np.testing.assert_allclose(p, np.diag([0.05 ** 2, 0.]), atol=1e-12)
    assert broken[1, 1] > 2.


def test_a_fragment_needs_a_recent_anchor_and_survives_the_decision_to_lie():
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, (322, 398), 41, (79, 173, 112), -1)
    patch, = check.patches(frame, 19.)
    assert patch.lower > check.LIMIT
    tracker = check.Fragment()
    assert tracker.follow(0, 0., [patch], None) is None
    assert tracker.follow(1, 0., [patch], (0., 0.65)) == patch
    assert tracker.follow(2, 0., [], None) is None
    assert tracker.follow(3, 0., [patch], None) == patch
    assert tracker.follow(4, math.pi, [patch], None) is None
    assert tracker.follow(6, 0., [patch], None) is None
    assert not list(check.patches(np.full_like(frame, 240), 19.))


def test_the_lie_frame_is_from_before_lowering_but_a_stale_one_is_not_evidence(monkeypatch):
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, (320, 350), 45, (79, 173, 112), -1)
    row = dict(pos=[0., 0.], heading=0., time=1., frame="a", frame_age=0.1, lie=False, lying=False,
               mats=[[0., 0.65, 8.]], asleep=False, getting_up=0.)
    lie = dict(row, time=2., frame="b", lie=True, asleep=True, mats=[])
    monkeypatch.setattr(check, "log_of", lambda w: [row, lie])
    monkeypatch.setattr(cv2, "imread", lambda path: frame)
    draws = np.zeros((4, 2))
    assert list(check.examine(7, draws))[-1]["veto"]
    lie["frame_age"] = 0.65
    assert not list(check.examine(7, draws))[-1]["veto"]
