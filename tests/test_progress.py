import numpy as np
from scipy.spatial.transform import Rotation

from robot import parallax, progress


def test_measurement_can_disagree_with_the_command_and_abstains_on_a_uniform_floor():
    a = np.random.default_rng(279).normal(0., 6., (100, 140)).astype(np.float32)
    b = np.roll(a, [4, -6], axis=(0, 1))
    mask = np.ones_like(a)
    mask[:10] = 0.
    step = np.array([0.18, 0.])
    found = progress.match((a * mask, mask), (b * mask, mask), step)
    np.testing.assert_allclose([found["dx"], found["dy"]], [0.04, -0.06])
    assert progress.match((a * 0, mask), (b * 0, mask), step) is None
    assert progress.match((a, mask), (b * 0, mask * 0), step) is None


def test_both_motion_hypotheses_use_the_same_cells_without_wrapping_the_border():
    image = np.random.default_rng(5).normal(0., 6., (60, 90)).astype(np.float32)
    mask = np.ones_like(image)
    shifted = np.roll(image, (7, -4), axis=(0, 1))
    assert progress.common_advantage((image, mask), (shifted, mask), 7, -4) < -0.9
    mask[7:] = 0.
    assert progress.common_advantage((image, np.ones_like(image)), (shifted, mask), 7, -4) is None


def test_held_out_truth_cannot_change_predictions_and_a_failed_match_uses_the_blind_model():
    train = [dict.fromkeys(progress.BASE + progress.VISUAL, 0.) | dict(
        walk=2, eligible=1, odom=0.16, truth=d, low=int(d < 0.08), visual_ratio=d / 0.16, peak=0.8)
             for d in (0.03, 0.14, 0.02, 0.12)]
    test = [dict(train[0], walk=3), dict(train[1], walk=3, peak=None, visual_ratio=None, still_advantage=None)]
    progress.predict(train + test, 3)
    before = [r["p_images"] for r in test]
    assert before[0] > before[1]
    assert test[1]["p_images"] == test[1]["p_base"]
    for r in test:
        r.update(low=1 - r["low"], truth=1. - r["truth"])
    progress.predict(train + test, 3)
    np.testing.assert_array_equal([r["p_images"] for r in test], before)


def test_rotation_of_unit_rays_is_not_parallax_but_motion_between_near_and_far_points_is():
    a = parallax.rays(parallax.GRID)
    turn = Rotation.from_euler("xyz", [4., -10., 6.], degrees=True)
    raw, residual = parallax.changes(a, turn.apply(a))
    assert np.median(raw) > 0.1 and np.max(residual) < 1e-10
    moved = a * np.where(np.arange(len(a)) % 2, 0.8, 3.)[:, None] + [0.1, 0., 0.]
    moved /= np.linalg.norm(moved, axis=1)[:, None]
    assert np.median(parallax.changes(a, turn.apply(moved))[1]) > 0.01


def test_flow_needs_texture_and_spatial_support_not_a_patch_on_the_claw():
    blank = np.zeros((240, 320), np.uint8)
    textured = np.random.default_rng(294).integers(0, 256, blank.shape, dtype=np.uint8)
    claw = blank.copy()
    claw[186:220, 128:202] = textured[186:220, 128:202]
    for a, b in ((blank, blank), (claw, claw), (textured, blank)):
        assert parallax.observe(a, b, 0.1)["support"] is None
    still = parallax.observe(textured, textured, 0.1)
    assert still["support"] > 0 and still["residual50"] < 1e-6


def test_parallax_cannot_see_held_out_truth_and_uses_the_blind_prediction_without_matches():
    train = [dict.fromkeys(progress.BASE, 0.) | dict(
        walk=2, eligible=1, odom=0.12, truth=d, low=int(d < 0.06), support=0.5,
        raw50=d, raw90=2*d, residual50=d/2, residual90=d) for d in (0.01, 0.15, 0.14, 0.02)]
    test = [dict(train[0], walk=3), dict(train[1], walk=3, support=None, p_base=0.8)]
    parallax.predict(train + test, 3)
    before = [r["p_residual"] for r in test]
    assert test[1]["p_raw"] == before[1] == 0.8
    for r in test:
        r.update(low=1 - r["low"], truth=1. - r["truth"])
    parallax.predict(train + test, 3)
    np.testing.assert_array_equal([r["p_residual"] for r in test], before)
