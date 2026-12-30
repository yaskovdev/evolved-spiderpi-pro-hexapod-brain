import numpy as np
import pytest

from robot import cause_report, return_scan, route_menu, width_pair, width_pair_report, width_pair_trial as trial
from spider import forage2d, world2d


def test_the_only_layout_change_is_the_side_of_the_third_post():
    for seed in (trial.TEST, trial.TEST + 17, trial.TEST + trial.NTEST - 1):
        start, posts, missed, ghost = trial.draw(seed, "rail")
        other, gate, hidden, false_wall = trial.draw(seed, "gate")
        assert start == other and ghost == false_wall
        np.testing.assert_array_equal(missed, hidden)
        assert posts[:2] == gate[:2] and posts[0][1] * posts[2][1] > 0
        assert posts[2] == (gate[2][0], -gate[2][1])
    with pytest.raises(ValueError):
        trial.draw(trial.TRAIN, "rail")
    with pytest.raises(ValueError):
        trial.draw(trial.TEST, "train")


def test_straight_and_no_departure_are_different_cases():
    for bend in (None, "", .12, "-0.12"):
        assert trial.alternative("train", bend) is None
        assert trial.alternative("patch", bend) is None
    for bend in (0., "0.0"):
        assert trial.alternative("train", bend) is None
        assert trial.alternative("rail", bend) == "residual"
    for bend in (-.24, "0.48"):
        assert trial.alternative("train", bend) == "simple"
        assert trial.alternative("gate", bend) == "residual"


def test_a_possible_disc_affects_only_the_unfiltered_sector_distances():
    p = np.zeros((return_scan.BLOCK, 4))
    p[:, 3] = world2d.SONAR_MAX
    p[0, 2:] = .35, .47
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    a, _ = cause_report.replay(p, walls, [1., 0.], width_pair.Scan(None))
    walls[-1, 3] = .80
    b, _ = cause_report.replay(p, walls, [1., 0.], width_pair.Scan(None))
    np.testing.assert_array_equal(a.inputs[:10], b.inputs[:10])
    assert np.min(b.inputs[10:16]) < np.min(a.inputs[10:16])
    np.testing.assert_array_equal(a.inputs[16:], b.inputs[16:])
    p[0, 2] *= -1
    mirrored, _ = cause_report.replay(p, walls, [1., 0.], width_pair.Scan(None))
    assert mirrored.full == -b.full
    np.testing.assert_allclose(mirrored.inputs, b.inputs)


def test_only_strict_contact_and_clean_gains_narrow_and_straight_still_uses_residual():
    p = np.zeros((return_scan.BLOCK, 4))
    p[:, 3] = world2d.SONAR_MAX
    p[0, 3] = .47
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    for change, fraction in (([-.1, -.1, .1], .5), ([0, .1, .1], 1.), ([-.1, .1, 0.], 1.)):
        scan = width_pair.Scan(None, lambda x: np.array([change]))
        _, bend = cause_report.replay(p, walls, [1., 0.], scan)
        assert abs(scan.full) >= .24 and bend == fraction * scan.full
    p[0, 3] = world2d.SONAR_MAX
    walls[-1, 2:5] = .76
    _, expected = cause_report.replay(p, walls, [1.30, 0.], route_menu.Scan("residual", None))
    scan = width_pair.Scan(None, lambda _: pytest.fail("no sonar bend to halve"))
    _, bend = cause_report.replay(p, walls, [1.30, 0.], scan)
    assert scan.full == 0. and bend == expected != 0.


def test_a_selected_walk_does_not_depend_on_its_outcome_and_widths_share_the_straight_branch():
    g = dict.fromkeys(trial.CONTROLS, dict(bend=".24", clean="1"))
    g["residual"] = dict(bend=".12", clean="0")
    models = dict.fromkeys(width_pair.FEATURES, lambda x: np.array([[-.1, 0., .1]]))
    info, choices = width_pair_report.select(g, None, np.zeros(22), models, False)
    assert choices["pair"] is g["residual"] and choices["wide"] is g["region"]
    assert width_pair_report.opportunities([choices])["pair_lost"] == 1
    g["residual"]["clean"] = "1"
    assert width_pair_report.select(g, None, np.zeros(22), models, False)[0] == info
    g["region"]["bend"] = "0.0"
    _, choices = width_pair_report.select(g, None, None, models, False)
    assert choices["wide"] is choices["pair"] is g["residual"]


def test_bootstrap_keeps_opposite_changes_in_a_matched_layout_pair_together():
    batch = []
    for seed in range(3):
        for hit in (0, 1):
            row = dict(seed=seed, hit=hit, clean=hit, touch=0, contact_s=0.)
            g = dict.fromkeys(width_pair_report.ARMS, row)
            g["pair"] = dict(row, hit=1 - hit, clean=1 - hit)
            batch.append(g)
    result = list(width_pair_report.intervals({("drag-ordinary", "all"): batch}))
    assert all(r["draws"] == 3 and r["low"] == r["high"] == 0. for r in result)
