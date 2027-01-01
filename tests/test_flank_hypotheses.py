import numpy as np
import pytest

from robot import body_query, flank_hypotheses as study


def test_placebo_swaps_whole_draws_including_the_bit_for_a_draw_with_no_departures():
    keys = [(room, f"{side}-{stream}", draw) for draw in (4290000, 4290002, 4290003)
            for room in ("gate", "centre") for stream in ("native", "block") for side in ("left", "right")]
    selected = study.samples(3, [4290002, 4290000, 4290001], keys)
    left = np.arange(0, 16, 2)
    np.testing.assert_array_equal(selected["left"], left)
    np.testing.assert_array_equal(selected["right"], left + 1)
    np.testing.assert_array_equal(selected["angles_left"], left)
    np.testing.assert_array_equal(selected["angles_right"], left + 1)
    # Fold 3 starts with bits 0, 0, 1. Only the third draw must flip.
    np.testing.assert_array_equal(selected["shuffle_left"], [0, 2, 4, 6, 9, 11, 13, 15])
    np.testing.assert_array_equal(selected["shuffle_right"], [1, 3, 5, 7, 8, 10, 12, 14])
    with pytest.raises(ValueError, match="incomplete"):
        study.samples(3, [4290000], keys[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        study.samples(3, [4290000], keys + keys[:2])


def test_different_placements_can_have_different_best_paths_and_peak_locations():
    _, lengths = body_query.queries(1.2)
    scores = np.ones((6, len(lengths), 25))
    scores[:2, :5] = 0.
    scores[0, :5, 0] = [.50, .59, .57, .53, .30]
    scores[1, :5, 0] = [.50, .10, .00, .27, .85]
    scores[1, 2, 12] = .57
    scores[2:4, 5] = .6
    scores[4:, 6] = .2
    chosen = study.choose(scores, lengths)
    assert chosen == dict(bothsides="straight", average="taper+12", blend="taper-12", regret="taper+24",
                          shuffle="taper+36", angles="taper-36")
    np.testing.assert_equal(study.choose(scores[[1, 0, 3, 2, 5, 4]], lengths), chosen)


def test_use_the_shortest_path_only_on_an_exact_tie():
    _, lengths = body_query.queries(1.2)
    scores = np.full((6, len(lengths), 25), .5)
    scores[:2, -2:] = np.nextafter(.5, 0.)
    assert study.choose(scores, lengths)["bothsides"] == "wide+84"
    scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        study.choose(scores, lengths)
