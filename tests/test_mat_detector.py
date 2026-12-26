import math

import cv2
import numpy as np

from robot.mat_detector import MAT, ground_to_image, detect

H, PITCH = 0.39, 16.9


def floor_frame(seed=0):
    rng = np.random.default_rng(seed)
    frame = np.empty((480, 640, 3), np.uint8)
    frame[:] = (120, 150, 190)
    return np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)


def test_finds_a_mat_drawn_where_it_would_lie():
    x, y = 1.5, 0.3
    frame = floor_frame()
    corners = [ground_to_image(x + a, y + b, H, math.radians(PITCH))
               for a, b in ((-MAT / 2, -MAT / 2), (-MAT / 2, MAT / 2), (MAT / 2, MAT / 2), (MAT / 2, -MAT / 2))]
    cv2.fillPoly(frame, [np.int32(corners)], (70, 70, 70))
    found = detect(frame, H, PITCH)
    assert found is not None
    bearing, distance, _ = found
    assert abs(distance - math.hypot(x, y)) < 0.1 * math.hypot(x, y)
    assert abs(math.degrees(bearing - math.atan2(y, x))) < 3


def test_plain_floor_has_no_mat():
    assert detect(floor_frame(1), H, PITCH) is None
