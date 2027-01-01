import json

import numpy as np
import pytest

from robot import cause_report, chair_entry, chair_entry_report, chair_entry_trial, return_scan, turn_back_report
from spider import forage2d, sonar_route, world2d


@pytest.mark.parametrize("offset", [-.36, .36])
def test_side_finishes_the_lateral_move_before_advancing_to_the_common_second_point(offset):
    def follow(goal, leg, remaining):
        return sonar_route.follow(goal, 0., 1., offset, leg, (1., 1., 1.), first_remaining=remaining)

    assert follow((1., 0.), 0, 1.)[0][1:] == (0., offset)
    assert follow((1., 0.), 0, .75)[0][1:] == (.25, offset)
    assert follow((1., -offset), 0, 1.) == follow((1., -offset), 1, .75)
    trace = dict(action=np.zeros((75, 4)), decision=np.zeros((3, 18)), signal=np.zeros((16, 6)))
    trace["action"][:25, 3] = 1.
    trace["decision"][:, 0] = [25, 50, 75]
    trace["decision"][:, 11:13] = [[1., 0.], [-offset, -1.], [-offset, -.75]]
    trace["signal"][10:, 2] = np.pi / 2
    assert turn_back_report.handoff(trace, offset, first_remaining=1.) == 50
    assert turn_back_report.handoff(trace, offset) == 75


def test_no_detour_means_straight_but_a_visual_choice_keeps_its_sign():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)

    def selected():
        return [cause_report.replay(samples, walls, [1.4, 0.], chair_entry.Scan(arm, None))[1]
                for arm in chair_entry.SHAPES]

    assert selected() == [0., 0.]
    walls[-1, 2] = .72
    assert selected() == [.36, .36]
    walls[-1] = walls[-1, ::-1]
    assert selected() == [-.36, -.36]


def test_history_contains_only_the_delivered_echo_and_previous_order():
    trace = dict(decision=np.zeros((3, 18)), signal=np.zeros((16, 6)), queue=np.zeros((3, 6)))
    trace["decision"][:, 0] = trace["queue"][:, 0] = [25., 50., 75.]
    trace["decision"][0, 11:13] = np.inf
    trace["signal"][[4, 5, 9, 10], 3] = [.6, .7, .8, .9]
    trace["queue"][0, 2:5] = [-1., .25, .05]
    saved = chair_entry_trial.history(trace, "50")
    first, last = json.loads(saved)
    assert first[11:13] == [None, None] and first[16:] == [.6, 0., 0., 0.]
    assert last[16:] == [.8, -1., .25, .05]
    trace["signal"][[5, 10], 3:] = 42.
    trace["decision"][1:, 13:] = trace["queue"][1:, 2:] = 99.
    trace["decision"][2] = 101.
    assert chair_entry_trial.history(trace, "50") == saved


def test_a_pair_of_successes_can_require_opposite_actions_on_identical_reports():
    history = json.dumps([[25.] + [0.] * 19])
    rows = {a: dict(clean="0") for a in chair_entry.OPTIONS}
    rows.update(joint=dict(history=history, depart="25", clean="0", touch="1"),
                side=dict(reused="sideleft"), diagonal=dict(reused="diagleft"))
    rows["sideright"]["clean"] = "1"
    a, first = chair_entry_report.choices(rows)
    assert first["rescued"] == first["side_wrong"] == 1
    rows["sideright"]["clean"] = "0"
    rows["sideleft"]["clean"] = "1"
    b, second = chair_entry_report.choices(rows)
    assert second["side_correct"] == 1
    pair = chair_entry_report.pair(a, b, True)
    assert pair["common"] == 0 and pair["same_conflict"] == pair["split"] == 1
    rows["straight"]["clean"] = "1"
    assert chair_entry_report.choices(rows)[1]["side_unique"] == 0
