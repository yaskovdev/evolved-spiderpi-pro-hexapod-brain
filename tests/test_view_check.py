import math

import numpy as np

from robot.view_check import Views, comparison, without_mat


def test_displacement_is_between_anchors_and_later_frames_cannot_change_an_immediate_decision():
    log = [dict(time=t, pos=(x, 0.), heading=h) for t, x, h in
           [(1, 3., 0.), (3, 4., 0.), (35, -2., 0.), (36, -2., math.pi)]]
    similarity = np.eye(4)
    similarity[0, 2], similarity[1, 2], similarity[1, 3] = 0.83, 0.62, 0.99
    views = Views(log, range(4), similarity)
    row = dict(reference=0, index=2, dx1=0., dy1=0., dx2=1., dy2=0., choice="open")
    result = comparison(views, row, ("old", "new"))
    assert result["choice"] == "old" and result["constant"] == "open"
    assert comparison(views, dict(row, delay=5.), ("old", "new"))["choice"] == "old"
    log[3]["heading"] = 0.
    more = Views(log, range(4), similarity)
    assert comparison(more, row, ("old", "new")) == result
    assert comparison(more, dict(row, delay=5.), ("old", "new"))["choice"] == "new"


def test_nearly_identical_views_and_overlapping_windows_do_not_authorise_a_match():
    log = [dict(time=t, pos=(x, 0.), heading=0.) for t, x in [(0, 0.), (1, 1.), (24, 0.), (30, 0.)]]
    views = Views(log, range(4), np.full((4, 4), 0.95))
    row = dict(reference=0, index=3, dx1=0., dy1=0., dx2=1., dy2=0., choice="old")
    assert comparison(views, row, ("old", "new"))["choice"] == "open"
    assert comparison(views, dict(row, index=2), ("old", "new"))["comparable1"] == 0


def test_green_is_removed_even_without_a_detection():
    frame = np.full((128, 128, 3), 90, np.uint8)
    frame[44:74, 44:74] = [20, 140, 20]
    image, fraction = without_mat(frame)
    assert fraction > 0.2
    assert np.max(image[:, :, 1]) < 110
