import numpy as np
import pytest

from robot import paired_error as camera, paired_views
from spider import forage2d


def test_pair_is_frozen_before_agreement_and_missing_fixes():
    views = [None, (0., 1.), (0., 1.30), (0., 1.01)]
    row, pair = paired_views.sample("walk", "a", "a", "test", np.arange(4), views,
                                    [np.zeros(3), np.zeros(3), None, np.zeros(3)], np.array([1., 0.]))
    assert (row["first"], row["second"], row["reason"]) == (1, 2, "no_pose")
    assert pair is None


def test_room_errors_rotate_the_eye_offset_and_handle_a_wrapped_heading():
    poses = np.array([[0., 0., -180.], [-1., -1., 90.]])
    disc = np.array([-1., 0.])
    yaw, delta, a, d = camera.geometry(poses, disc)
    np.testing.assert_allclose(a, 0., atol=1e-12)
    np.testing.assert_allclose(d, 1. - forage2d.CAMERA_X)
    err = camera.errors(yaw, delta, a, d + [.1, .2])
    np.testing.assert_allclose(err, [[-10., 0.], [0., 20.]], atol=1e-12)
    gap, miss, wrong = camera.metrics(err)
    assert gap == pytest.approx(np.sqrt(500)) and miss == pytest.approx(gap / 2) and not wrong


def test_repeated_error_can_agree_exactly_but_miss_the_disc_and_both_views_must_pass():
    geo = camera.geometry(np.zeros((2, 3)), np.array([1. + forage2d.CAMERA_X, 0.]))
    draws = np.zeros((2, 3, 2))
    draws[:, 0, 1] = 2.
    draws[1, 2, 1] = -6.
    gap, miss, wrong = camera.forecast(geo, draws, 1.)
    np.testing.assert_allclose(gap, 0.)
    np.testing.assert_allclose(miss, 16.)
    assert wrong.all()
    gap, miss, wrong = camera.forecast(geo, draws, 0.)
    assert len(gap) == 1 and not wrong.any() and not miss.any()


def test_placement_weighting_does_not_count_two_exposures_as_two_independent_positions():
    rows = []
    for unit, gain in (("A", 4.), ("A", 2.), ("B", 1.)):
        for model in camera.MODELS:
            rows.append(dict(kind="hold", setting="test", visible=1, unit=unit, reason="", model=model, wrong=0,
                             gap=2., miss=3., gap_covered=1, miss_covered=1, predicted=.1, accepted=100,
                             gap_crps=6. if model == "fresh" else 6. - gain, miss_crps=3.))
    _, share, _ = camera.summarize(rows)
    assert share["gap_crps_change"] == -2.
    assert (share["gap_crps_lo"], share["gap_crps_hi"]) == (-3., -1.)
