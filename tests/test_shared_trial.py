import numpy as np
import pytest

from robot import flank_trial, midpost_report, midpost_trial, shared_trial


def test_centre_twin_moves_one_post_without_changing_the_original_or_resampling_the_sensor_errors():
    for _, layout, seed in shared_trial.keys(pilot=True):
        start, posts, mask, ghost = flank_trial.draw(seed, layout)
        before = np.asarray(posts).copy()
        moved, sites, hidden, phantom = midpost_trial.draw(seed, layout)
        assert moved == start and phantom == ghost
        np.testing.assert_array_equal(hidden, mask)
        assert before[0, 1] != 0.
        np.testing.assert_array_equal(flank_trial.draw(seed, layout)[1], before)
        before[0, 1] = 0.
        np.testing.assert_array_equal(sites, before)


def test_carry_uses_only_the_old_label_on_the_new_proposal_and_requires_both_departures():
    default = dict(arm="spinhold", goal="1", bend="0.0")
    gate = dict(spinhold=default, lanepair=default)
    centre = dict(spinhold=dict(arm="spinhold", goal="2", bend="-0.36"),
                  straight=dict(arm="straight", goal="2", bend="0.0"))
    assert midpost_report.carry(gate, centre) is centre["spinhold"]
    gate["lanepair"] = dict(arm="straight", goal="1", bend="0.0")
    assert midpost_report.carry(gate, centre) is centre["straight"]
    for missing in (gate, centre):
        old = missing["spinhold"]["bend"]
        missing["spinhold"]["bend"] = ""
        assert midpost_report.carry(gate, centre) is centre["spinhold"]
        missing["spinhold"]["bend"] = old


def test_extra_routes_can_be_added_but_the_old_selected_motion_must_still_match(tmp_path):
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    controls = {f"{a}_action": np.zeros((2, 4)) for a in shared_trial.early_trial.prior.CONTROLS}
    track = dict(controls, straight_action=np.eye(4), straight_views=np.array([np.nan, .42]))
    np.savez(old, **track)
    np.savez(new, **track, **{"hold+36_action": np.ones((1, 4))})
    labels, n = shared_trial.match(old, new)
    assert "straight" in labels.split(",") and n == len(track)
    track["straight_views"][1] += .01
    np.savez(new, **track)
    with pytest.raises(AssertionError, match="straight_views"):
        shared_trial.match(old, new)
    del track["straight_views"]
    np.savez(new, **track)
    with pytest.raises(ValueError, match="changed fields"):
        shared_trial.match(old, new)
