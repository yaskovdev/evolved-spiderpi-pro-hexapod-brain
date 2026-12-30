import cv2
import numpy as np
import pytest

from robot.overhead_pair import disc_of
from robot.paired_report import rim_shift, signed_cm


def test_pale_disc_sets_the_scale_not_a_saturated_speck_or_a_long_strip():
    hsv = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(hsv, (306, 210), 65, (61, 70, 227), -1)
    cv2.circle(hsv, (20, 30), 2, (60, 255, 255), -1)
    cv2.rectangle(hsv, (30, 320), (600, 350), (60, 255, 255), -1)
    centre, scale = disc_of(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0.25)
    np.testing.assert_allclose(centre, [306, 210], atol=1)
    assert scale == pytest.approx(0.25 / 130, rel=0.01)


def test_no_scale_from_a_clipped_disc_and_green_noise():
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, (20, 150), 50, (0, 255, 0), -1)
    cv2.circle(frame, (100, 200), 4, (0, 255, 0), -1)
    with pytest.raises(ValueError, match="disc"):
        disc_of(frame, 0.25)


def test_a_moved_disc_can_change_a_landing_even_with_half_its_rim_hidden():
    first = np.zeros((350, 350), np.uint8)
    last = np.zeros_like(first)
    cv2.circle(first, (175, 175), 62, 255, -1)
    cv2.circle(last, (145, 195), 62, 255, -1)
    last[:, :148] = 0
    shift, _ = rim_shift(first, last)
    np.testing.assert_allclose(shift, [-30, 20], atol=1)
    pose = np.array([0., 0., 90.])
    disc = np.array([.23, .0])
    assert signed_cm(pose, disc) < 0 < signed_cm(pose, disc + shift * [.002, -.002])
    with pytest.raises(ValueError, match="rim"):
        rim_shift(first, np.zeros_like(first))
