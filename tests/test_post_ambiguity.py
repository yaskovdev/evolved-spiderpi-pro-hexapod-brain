import numpy as np
import pytest

from robot import post_ambiguity as ambiguity
from robot import post_ambiguity_report as report


def four(choices):
    walks = []
    for i, options in enumerate(choices):
        prefix = np.zeros((6, 4)), np.zeros((1, 13)), np.zeros((25, 3))
        prefix[1][0, 11:13] = np.nan
        walks.append(ambiguity.Approach(("gate", "centre")[i // 2], ("left", "right")[i % 2],
                                        (None, None, 25), prefix, "clean", set(options)))
    return walks


def test_pairwise_routes_need_not_have_an_offset_common_to_all_four():
    walks = four(("ab", "bc", "ac", "abc"))
    result = ambiguity.compare(walks)
    assert result["pairwise_only"] and not result["one"] and not result["history"]
    assert result["post"] and result["flank"] and result["free"]
    walks[3].clean.clear()
    walks[3].prefix = None
    result = ambiguity.compare(walks)
    assert not result["pairwise_only"] and not any(result[k] for k in ambiguity.BOUNDS)


def test_a_chain_of_small_differences_requires_one_action_even_if_the_ends_differ():
    walks = four(("a", "a", "b", "b"))
    for w, distance in zip(walks, (0., .06, .12, .18)):
        w.prefix[0][2, 3] = distance
    result = ambiguity.compare(walks)
    assert result["post"] and not result["flank"] and result["history"]
    assert not result["echo"] and not result["both"]
    for w in walks[2:]:
        w.prefix[1][-1, 10] = .10
    result = ambiguity.compare(walks)
    assert result["camera"] and result["both"] and not result["clock"]


def test_the_two_channels_together_can_break_both_chains():
    walks = four(("a", "b", "b", "a"))
    for w, echo, camera in zip(walks, (0., 0., .2, .2), (0., .2, 0., .2)):
        w.prefix[0][-1, 3] = echo
        w.prefix[1][0, 4] = camera
    result = ambiguity.compare(walks)
    assert not result["echo"] and not result["camera"] and result["both"]
    assert not result["post"] and not result["flank"]


def test_a_change_in_step_direction_alone_can_allow_different_routes():
    walks = four(("a", "b", "a", "b"))
    for i, w in enumerate(walks):
        side = 1 if i % 2 else -1
        w.clock = side, 5, 25
        w.prefix[2][5, 2] = side
    result = ambiguity.compare(walks)
    assert result["clock"] and result["flank"] and not result["post"]


def test_keep_a_refusal_but_reject_a_missing_or_mistimed_departure():
    from robot import early_routes

    row = dict(room="gate", layout="left-block", seed="1", schedule="turn", tick="", departure="",
               clean=1, hit=1)
    menu = dict(spinhold=row)
    case = dict(offers=[], menus=dict(turn=menu), retry=row)
    walk = report.approach(case, {})
    assert walk.status == "no_departure" and not walk.clean
    row["departure"] = "50"
    with pytest.raises(ValueError, match="missing or unexpected"):
        report.approach(case, {})
    menu.update({a: dict(clean=0, hit=int(a == "straight")) for a in early_routes.PATHS})
    prefix = np.zeros((11, 4)), np.zeros((2, 13)), np.zeros((50, 3))
    history = {("turn", "left-block", 1): prefix}
    prefix[1][:, 0] = [26, 50]
    row["inputs"] = report.trial.fingerprint(prefix)
    with pytest.raises(ValueError, match="wrong input prefix"):
        report.approach(case, history)
    prefix[1][0, 0] = 25
    row["inputs"] = report.trial.fingerprint(prefix)
    walk = report.approach(case, history)
    assert walk.status == "contact" and not walk.clean


def test_only_the_last_delivered_echo_differs_including_the_no_return_code():
    walks = four(("a", "a", "b", "b"))
    for w in walks:
        w.prefix[0][:, 3] = 4.
        w.prefix[1][:, 4:11] = 2.
    for w in walks[2:]:
        w.prefix[0][-1, 3] = .8
    result = ambiguity.compare(walks)
    assert result["echo"] and result["both"] and result["history"] and not result["camera"]
