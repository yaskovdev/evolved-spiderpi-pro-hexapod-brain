from types import SimpleNamespace

import numpy as np
import pytest

from robot import centre_error as camera, centre_report, four_post_report, staged_trial
from spider import forage2d


def test_anchor_uses_the_camera_eye_not_the_body_and_only_a_reported_view():
    room = SimpleNamespace(initial=[-1.5 * np.pi], initial_disc=np.array([0., 1. + forage2d.CAMERA_X]))
    first = dict(seen=[True], bearing=[camera.ANGLE], distance=[1. - 2. * camera.RANGE])
    point, error = camera.anchor(room, first)
    np.testing.assert_allclose(point, [0., 1.], atol=1e-14)
    np.testing.assert_allclose(error, [1., -2.])
    assert camera.anchor(room, dict(seen=[False])) is None


@pytest.mark.parametrize("model", ("nearby", "fixed"))
def test_missed_ticks_advance_the_noise_clock_but_not_the_conditioning_history(monkeypatch, model):
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., .08))
    room = SimpleNamespace(initial=[0.], initial_disc=np.array([1. + forage2d.CAMERA_X, 0.]))
    first = dict(seen=[True], bearing=[camera.ANGLE], distance=[1. - camera.RANGE])
    reporter = camera.Report(room, first, model=model)
    rng = np.random.default_rng(133)
    raw = np.random.default_rng(133).normal(size=(3, 2))
    for seen, angle in ((False, 0.), (True, 0.), (True, np.radians(28.))):
        reporter((np.array([seen]), np.array([angle]), np.ones(1), np.zeros(1)), rng)
    np.testing.assert_allclose(reporter.log[1], .9 * np.array([1., -1.]) + np.sqrt(.19) * raw[1])
    a = .9 if model == "fixed" else .9 * np.exp(-.5)
    mean = a / 1.9 * (np.array([1., -1.]) + reporter.log[1])
    np.testing.assert_allclose(reporter.log[2], mean + np.sqrt(1. - 2. * a * a / 1.9) * raw[2])


def test_fresh_preserves_the_exact_observation_and_downstream_draws(monkeypatch):
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., .08))
    reporter = camera.Report(None, None, model="fresh")
    a, b = np.random.default_rng(23), np.random.default_rng(23)
    for seen in (False, True, True, False):
        view = np.array([seen]), np.array([-.2]), np.array([1.3]), np.array([0 if seen else -1])
        for x, y in zip(reporter(view, a), forage2d.told_sight(view, b), strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.normal(size=7), b.normal(size=7))


def test_a_missing_first_report_does_not_condition_the_next_detection_on_zero(monkeypatch):
    monkeypatch.setattr(forage2d, "MAT_NOISE", (4., .08))
    reporter = camera.Report(None, dict(seen=[False]), model="fixed")
    rng = np.random.default_rng(25)
    first, second = np.random.default_rng(25).normal(size=(2, 2))
    for _ in range(2):
        reporter((np.ones(1, bool), np.zeros(1), np.ones(1), np.zeros(1)), rng)
    np.testing.assert_array_equal(reporter.log[0], first)
    np.testing.assert_allclose(reporter.log[1], .9 * first + np.sqrt(.19) * second)


def test_opposite_outcomes_for_a_and_b_cancel_only_when_the_original_pair_is_resampled():
    condition = "view-fresh-ordinary"
    groups = {}
    for seed in range(48):
        side = seed % 2
        row = dict.fromkeys(four_post_report.METRICS, 0)
        row.update(seed=seed, walk="ab"[side] + str(1 + (seed // 2) % 6), hit=side)
        g = dict.fromkeys(staged_trial.ARMS, row)
        g["joint"] = dict(row, hit=1 - side)
        groups[condition, "patch", seed] = g
    rows = centre_report.comparisons(groups, {(condition, "patch"): list(groups.values())})
    ranges = {r["unit"]: (r["low"], r["high"]) for r in rows
              if (r["arm"], r["base"], r["metric"]) == ("joint", "region", "hit")}
    assert ranges["pair"] == (0., 0.) and ranges["walk"][0] < 0. < ranges["walk"][1]
