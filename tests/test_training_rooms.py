import numpy as np
import pytest

from robot import body_query, training_rooms as study, training_rooms_fit


def test_both_rooms_and_all_versions_of_a_held_draw_are_kept_out_of_every_training_list():
    keys = [(room, layout, draw) for draw in (1, 2, 3) for room in ("gate", "centre")
            for layout in ("left-native", "right-native", "left-block", "right-block")]
    keys = np.asarray(keys[:-1])
    old = np.asarray([("old", "all", i) for i in range(20)])
    samples = study.samples(1, [2], keys, old)
    for name, indices in samples.items():
        assert len(set(indices)) == len(indices) == 6
        if name != "distant":
            assert set(keys[indices, 2]) == {"1", "3"}
    gate, centre = samples["gateonly"], samples["centreonly"]
    assert set(keys[gate, 0]) == {"gate"} and set(keys[centre, 0]) == {"centre"}
    np.testing.assert_array_equal(samples["mixed"], np.r_[gate[:3], centre[:3]])
    np.testing.assert_array_equal(samples["directions"], samples["mixed"])
    old[0, 2] = "4290000"
    with pytest.raises(ValueError, match="overlapping"):
        study.samples(1, [2], keys, old)


def test_normalisation_uses_only_the_unique_selected_departures():
    x = np.array([[[1., 3.], [2., 3.]], [[9., 7.], [11., 6.]], [[3., 3.], [6., 3.]]])
    moments = np.stack((x.sum(axis=1), (x**2).sum(axis=1)), axis=1)
    mean, scale = training_rooms_fit.scaling(moments, [2, 0], 2)
    np.testing.assert_allclose(mean, [3., 3.])
    np.testing.assert_allclose(scale, [np.sqrt(3.5), .05])


def test_held_out_forecasts_use_min_even_for_near_ties():
    points, lengths = body_query.queries(1.2)
    values = np.full((len(study.METHODS), *points.shape[:2]), .4)
    values[0, -1] -= 1e-12
    choices = study.choose(values, lengths)
    assert choices["mixed"] == body_query.ROUTES[-1]
    assert choices["directions"] == "straight"
    with pytest.raises(ValueError, match="forecasts"):
        study.choose(values[:-1], lengths)


def test_point_error_uses_all_queries_but_clearance_uses_only_the_chosen_path():
    from robot.training_rooms_report import diagnose

    points, lengths = body_query.queries(1.6)
    sites = np.array([[.8, 0.], [4., 1.], [5., 2.], [6., 3.]])
    values = np.zeros((len(study.METHODS), *points.shape[:2]))
    values[0, 0, 12] = 1.
    choices = study.choose(values, lengths)
    row = diagnose(("gate", "left-native", 1), choices, (values, lengths), sites, 1.6)
    assert row["brier_mixed"] == pytest.approx(row["brier_directions"] - 1 / 525)
    assert not row["clear_directions"]
    choices["mixed"] = "wide+84"
    wide = diagnose(("gate", "left-native", 1), choices, (values, lengths), sites, 1.6)
    assert wide["clear_mixed"] and wide["brier_mixed"] == row["brier_mixed"]
