import numpy as np

from robot import priority_choices as priority, priority_stages, rank_routes


def test_band_uses_only_admitted_scores_and_keeps_the_original_if_none_pass():
    scores = np.tile([.5, .4, .2, .5], (len(rank_routes.MENU), 1))
    scores[1] = [.95, .3, .28, .5]
    scores[2] = [.75, .4, .23, .5]
    checked = priority.choose(scores, "risk5", True)
    assert checked.index == 2
    assert np.flatnonzero(checked.admitted).tolist() == [2]
    assert priority.choose(scores, "risk5", False).index == 1
    scores[2, 2] = .2
    assert priority.choose(scores, "risk5", True).index == 0
    assert priority.choose(scores, "clean", True).index == 0


def test_five_points_are_inclusive_one_is_strict_and_final_ties_use_menu_order():
    scores = np.zeros((len(rank_routes.MENU), 4))
    scores[1:5] = [[.8, .5, .3, .6], [.8 - .01, .5, .34, .6],
                   [.8 - .05, .5, .4, .6], [.8 - .04, .5, .4, .6]]
    assert priority.choose(scores, "risk1", True).index == 1
    assert priority.choose(scores, "risk5", True).index == 3
    assert priority.choose(scores, "near5", True).index == 4
    scores[2, 2] = .4 - .05
    assert priority.choose(scores, "near5", True).index == 2
    assert priority.choose(scores, "clean", True).index == 3


def test_count_only_the_first_loss_of_the_last_clean_path():
    scores = np.zeros((len(rank_routes.MENU), 4))
    scores[1:4] = [[.62, .5, .5, .5], [.8, .5, .3, .5], [.78, .5, .4, .5]]
    choice = priority.choose(scores, "risk5", True)
    clean = np.zeros(len(scores), bool)
    assert priority_stages.stage(clean, None) == "no_departure"
    assert priority_stages.stage(clean, choice) == "no_clean"
    for index, expected in enumerate(("checks", "band", "ranking", "clean")):
        clean[index] = True
        assert priority_stages.stage(clean, choice) == expected
    assert priority_stages.stage(clean, None) == "clean_without_departure"
