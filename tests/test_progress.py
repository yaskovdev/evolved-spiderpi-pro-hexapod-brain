import numpy as np

from robot import progress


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
