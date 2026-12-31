import numpy as np

from robot import frozen_sweep_choices as replay, mirror_trial, width_pair


def test_replay_matches_online_forecasts_with_duplicate_views_and_low_variance():
    rng = np.random.default_rng(356)
    x = rng.normal(size=(16, 35))
    x[:3] = x[3]
    x[:, 0] *= .002
    x[:, 1] = 1.
    y = rng.integers(-1, 2, size=(16, 3))
    test = np.vstack((x[:1], (x[4:7] + x[7:10]) / 2))
    saved = width_pair.Predictor(x, y)(test)
    np.testing.assert_allclose(replay.predict(x, y, test), saved, rtol=0., atol=1e-12)


def test_archive_keeps_a_rejected_offer_but_only_reports_up_to_its_release(tmp_path):
    key = "view-mid-both", "ahead-flare", 3560000
    name = mirror_trial.filename(key)
    row = dict(departure="175", interrupt="225", accepted="0")
    signals = np.zeros((101, 6))
    signals[:, 4] = 2.
    signals[70, 3] = .52
    signals[71:, 3] = .12
    decisions = np.zeros((20, 18))
    decisions[:, 0] = 25 * np.arange(1, 21)
    decisions[14:, -2] = 1.
    np.savez(tmp_path / name, finish_signal=signals, finish_decision=decisions, finish_change=[.1, 0., 0.])
    replay.extract(tmp_path, {key: {"finish": row}})
    with np.load(tmp_path / "histories.npz") as z:
        np.testing.assert_array_equal(z[name + "_signal"], signals[11:71, :4])
        np.testing.assert_array_equal(z[name + "_decision"][:, 0], np.arange(75, 351, 25))
        assert not z[name + "_rest"].any()
        np.testing.assert_array_equal(z[name + "_change"], [.1, 0., 0.])
