import math

import cv2
import numpy as np
import pytest

from robot import mat_detector as eye, rim
from spider import rim_return
from spider.landing import DISC


def test_only_a_long_enough_arc_can_supply_a_centre():
    angles = np.linspace(-0.25, 0.25, 80)
    points = DISC * np.column_stack((np.cos(angles), np.sin(angles))) + [0.5, 0.02]
    assert rim.circle(points) is None
    assert rim.circle(np.column_stack((np.linspace(0.2, 0.4, 80), np.zeros(80)))) is None


@pytest.mark.parametrize("x,y", [(0.26, 0.02), (0.45, -0.34)])
def test_mask_and_frame_edges_are_not_part_of_the_rim(x, y):
    frame = np.zeros((480, 640, 3), np.uint8)
    a = np.linspace(0., math.tau, 240)
    u, v = eye.ground_to_image(x + DISC * np.cos(a), y + DISC * np.sin(a), 0.39, math.radians(50))
    cv2.fillConvexPoly(frame, np.rint(np.column_stack((u, v))).astype(np.int32), (60, 150, 110))
    row, left, right = eye.CLAWS
    frame[row:, left:right] = 0
    np.testing.assert_allclose(rim.detect(frame, 50.), [x, y], atol=0.005)


def test_after_tilt_the_scene_indexes_the_table_but_only_a_measurement_reaches_the_brain():
    table = np.full((len(rim_return.X), len(rim_return.Y), 2), np.nan)
    table[rim_return.X.index(16), rim_return.Y.index(0)] = [0.36, -0.07]
    trial = rim_return.PixelTrial(4, 45, False, table)
    trial.start[:] = [0, 0, 0, -1]
    view = np.array([True, True, False, True]), np.zeros(4), np.array([0.4, 0.5, 0.4, 0.7]), np.zeros(4, int)
    seen, angle, distance, which = trial.view(2, view)
    assert seen.tolist() == [True, False, False, True]
    assert which.tolist() == [0, -1, -1, 0]
    np.testing.assert_allclose(distance[seen], [math.hypot(0.36, 0.07), 0.7])
    np.testing.assert_allclose(angle[seen], [math.atan2(-0.07, 0.36), 0.])


def test_two_arcs_beside_closed_jaws_can_belong_to_a_single_near_disc():
    frame = np.zeros((480, 640, 3), np.uint8)
    a = np.linspace(0., math.tau, 240)
    u, v = eye.ground_to_image(0.45 + DISC * np.cos(a), DISC * np.sin(a), 0.39, math.radians(16.9))
    cv2.fillConvexPoly(frame, np.rint(np.column_stack((u, v))).astype(np.int32), (60, 150, 110))
    cv2.fillPoly(frame, [rim.OUTLINE], (0, 0, 0))
    assert rim.detect(frame, 16.9) is None
    result = rim.sensitivity(frame, 16.9)
    assert result["outline"] is None
    np.testing.assert_allclose(result["pooled"], [0.45, 0.], atol=0.01)

    cv2.rectangle(frame, (50, 465), (72, 479), (60, 150, 110), -1)
    assert rim.sensitivity(frame, 16.9)["pooled"] is None
