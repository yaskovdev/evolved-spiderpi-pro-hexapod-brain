from types import SimpleNamespace

import numpy as np
import pytest

from robot import blank_turn, branch_window, early_branch, early_branch_audit as audit


@pytest.mark.parametrize("path,first,leg,fraction", [("straight", 0., 2, 0.), ("hold-24", -.24, 0, 1.),
                                                     ("taper+48", .48, 0, .5)])
def test_switch_is_before_the_new_command_and_restarts_only_the_waypoints(monkeypatch, path, first, leg, fraction):
    def follow(scan, *args):
        scan.records.append((scan.offset[0], scan.leg[0], scan.second_fraction, scan.axis[0], scan.distance[0]))
        scan.leg[0] = 1

    monkeypatch.setattr(blank_turn.Scan, "decide", follow)
    monkeypatch.setattr(blank_turn.Scan, "choose", lambda *args: .12)
    monkeypatch.setattr(early_branch.belief_step, "relative_marks", lambda memory: (memory, None))
    scan = early_branch.Scan(None, 2, path)
    scan.records = [None] * 11
    scan.distance[0], scan.axis[0] = 1.3, .8
    scan.offset[0] = scan.choose(0, None)
    for _ in range(4):
        scan.decide(dict(alive=[True]), SimpleNamespace(memory=np.array([[.6, .3]])), None, np.zeros((1, 4)))
    assert scan.records[12] == (.12, 1, .5, .8, 1.3)
    assert scan.records[13] == (first, leg, fraction, .8, 1.3)
    assert scan.records[14][1] == 1 and scan.changed == 13


def test_unavailable_decision_does_not_defer_a_change_to_another_tick(monkeypatch):
    monkeypatch.setattr(blank_turn.Scan, "decide", lambda scan, *args: scan.records.append(None))
    monkeypatch.setattr(early_branch.belief_step, "relative_marks", lambda memory: (memory, None))
    scan = early_branch.Scan(None, 1, "wide+60")
    scan.leave, scan.offset[0] = 0, -.12
    for x in (1., np.inf, .8):
        scan.decide(dict(alive=[True]), SimpleNamespace(memory=np.array([[x, 0.]])), None, np.zeros((1, 4)))
    assert scan.changed is None and scan.offset[0] == -.12
    decisions = np.zeros((4, 18))
    decisions[:, 0] = [25, 50, 75, 100]
    decisions[1, 11] = np.inf
    decisions[2, -2] = 1.
    available = [k for k in (25, 50, 75, 100) if audit.available(dict(decision=decisions), k, 4)]
    assert available == [25]


@pytest.mark.parametrize("choice, seconds, bend, changed", [("spinhold", 64, .12, None), ("taper-48", 64, -.48, 6),
                                                            ("taper-48", 7, .12, None)])
def test_gain_locks_at_departure_and_keeps_the_original_until_due(monkeypatch, choice, seconds, bend, changed):
    from robot import rank_routes

    def follow(scan, *args):
        scan.records.append(scan.offset[0])

    def predict(x):
        assert x == (5, .4)
        return choice

    monkeypatch.setattr(blank_turn.Scan, "choose", lambda *args: .12)
    monkeypatch.setattr(blank_turn.Scan, "decide", follow)
    monkeypatch.setattr(rank_routes, "features", lambda t, *args: (t, args[-1][0, 0]))
    monkeypatch.setattr(early_branch.belief_step, "relative_marks", lambda memory: (memory, None))
    scan = early_branch.Gain(None, 2, predict, seconds)
    scan.records, scan.walls = [None] * 4, np.array([[.4]])
    scan.offset[0] = scan.choose(0, None)
    scan.walls[0, 0] = .1
    for _ in range(4):
        scan.decide(dict(alive=[True]), SimpleNamespace(memory=np.array([[.6, .3]])), None, np.zeros((1, 4)))
    assert scan.records[4:] == [.12, .12, bend, bend]
    assert scan.choice == choice and scan.changed == changed


def test_a_shadow_can_increase_the_delivered_range_and_the_exposure_precedes_delivery():
    actual = np.array([[2., .3], [.8, .5]])
    absent = np.array([[.9, .302], [.805, .75]])
    events = list(audit.differences("leg0", [25, 50], [20, 46], actual, absent, "sector"))
    assert [(e["channel"], e["tick"], e["exposure"], e["delivered"] < e["omitted"]) for e in events] == [
        (0, 25, 20, False), (1, 50, 46, True)]


def test_only_the_struck_post_in_the_open_closed_window_counts_and_a_tied_force_follows_the_decision():
    strike = dict(touch="1", obstacle="leg0", first_s="5.0")
    start = dict(departure="75", seen="50,75,150", at2="1")
    alarm = dict(clean="4", warn_alarm="0")
    clean = dict(clean="1", touch="0", digest="same")
    signal = dict(post="leg0", sensor="sonar", delivered="4", omitted="2")
    events = [dict(signal, tick=75), dict(signal, tick=100, post="leg1"), dict(signal, tick=130)]

    def count():
        return branch_window.opportunity(strike, start, alarm, events, [clean, clean], 2)

    result = count()
    assert result["rescued"] and result["earlier"] and not result["fresh"] and not result["mat"]
    assert result["two"] and not result["distinct"]
    events.append(dict(signal, tick=125))
    result = count()
    assert result["joint_missed"] and result["joint_sonar"] and not result["joint_new"] and not result["joint_shorter"]
    strike["first_s"] = "4.998"
    with pytest.raises(ValueError, match="shared past"):
        count()
