import numpy as np
import pytest

from robot import flank_report, flank_trial as trial, sector_blocks


def test_only_the_added_posts_move_or_disappear():
    for seed in trial.PILOT:
        start, gate, mask, ghost = trial.draw(seed, "open-native")
        for stream in trial.STREAMS:
            left, right = [trial.draw(seed, f"{room}-{stream}") for room in ("left", "right")]
            for world, posts, hidden, error in (left, right):
                assert world == start and error == ghost and posts[:2] == gate
                np.testing.assert_array_equal(hidden[:2], mask)
            np.testing.assert_array_equal(left[2], right[2])
            flank = np.asarray(left[1][2:])
            assert (flank[:, 1] > 0.).all()
            np.testing.assert_array_equal(flank * [1., -1.], right[1][2:])


def test_longer_clock_preserves_old_reports_and_finishes_with_a_real_block(monkeypatch, tmp_path):
    bank = {"walk": np.arange(105).reshape(15, 7)}
    monkeypatch.setattr(sector_blocks, "library", lambda _: bank)
    old = sector_blocks.sequences(tmp_path, 381)["block"]
    new = sector_blocks.sequences(tmp_path, 381, 64)["block"]
    np.testing.assert_array_equal(new[:len(old)], old)
    assert any(np.array_equal(new[60:64], bank["walk"][i:i + 4]) for i in range(12))
    with pytest.raises(ValueError, match="whole blocks"):
        sector_blocks.sequences(tmp_path, 381, 63)


def test_no_departure_and_matching_route_have_different_denominators_but_the_same_motion():
    stop = dict(bend="", stop="near")
    assert trial.selected(dict(spinhold=stop), "rank") is stop
    assert trial.selected(dict(spinhold=stop), "wide+84") is stop
    walk = dict(bend="0.0", rank="spinhold", pool="wide+84")
    group = {"spinhold": walk, "wide+84": dict(bend="0.84")}
    assert trial.selected(group, "rank") is walk
    assert trial.selected(group, "pool") is group["wide+84"]


def test_a_hit_after_a_flank_graze_does_not_make_a_clean_pair():
    good = dict(seed=83, layout="left-block", stop="rest", clean="1", touch="0", hit="1", any_load=1,
                any_clean=1, obstacle="", audit=dict(change_tick=""))
    graze = dict(good, layout="right-block", touch="1", clean="0", obstacle="leg3", any_clean=0,
                 audit=dict(change_tick="0"))
    pair = flank_report.together(good, graze)
    assert pair["two_hit"] and not pair["two_clean"] and pair["either_touch"]
    stopped = dict(graze, stop="near", touch="0", hit="0", any_load=0, obstacle="")
    case = dict(spinhold=flank_report.score(stopped), rank=flank_report.score(graze))
    swap = flank_report.flows([case], "rank", "spinhold")
    assert swap["new_flank"] == swap["safe_stop_to_contact"] == swap["changed"] == 1
    assert not swap["new_gate"]
    with pytest.raises(ValueError, match="first contact"):
        flank_report.score(dict(graze, layout="open-block"))
