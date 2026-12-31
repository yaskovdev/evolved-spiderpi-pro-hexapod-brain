import math

import numpy as np
import pytest

from robot import after_shift as shift, after_shift_report as report, blank_turn


def test_stay_uses_the_mat_bearing_not_the_command_or_the_rim_point(monkeypatch):
    def aim_at_rim(scan, i, points):
        scan.axis[i] += .1
        scan.goal = 2
        return .12

    monkeypatch.setattr(blank_turn.Scan, "choose", aim_at_rim)
    for arm, sign in (("stay", 1), ("cross", -1)):
        scan = shift.Scan(None, arm)
        scan.tried = 1
        scan.lateral = {1: -.5}
        scan.polls = [(0., 1., 0., 0.)] * 10 + [(1., 0., 0., 0.), (1.08, .004, 0., 0.)]
        assert scan.choose(0, None) == sign * .36
        assert scan.goal == 2 and scan.second_fraction == 1.
        assert scan.shift_m == pytest.approx(.004)


def test_turning_to_face_the_other_way_reverses_the_side():
    for angle in (0., .81, 3.8):
        delta = np.array([-math.sin(angle), math.cos(angle)]) * .06
        for turn, expected in ((0., "hold+36"), (math.pi, "hold-36")):
            motion = shift.transverse([0., 0.], delta, angle + turn)
            assert shift.route("stay", motion) == expected
            assert shift.route("cross", motion) == shift.route("stay", -motion)


def test_no_step_or_zero_transverse_motion_keeps_original_route(monkeypatch):
    monkeypatch.setattr(blank_turn.Scan, "choose", lambda *args: -.24)
    for arm in ("stay", "cross"):
        scan = shift.Scan(None, arm)
        assert scan.choose(0, None) == -.24
        assert scan.choice is None
        scan.tried = 0
        scan.lateral = {0: .5}
        scan.polls = [(0., 0., 0., 0.)] * 6 + [(.05, 0., 0., 0.)]
        assert scan.choose(0, None) == -.24
        assert scan.choice == "reveal" and scan.second_fraction == .5


def test_contact_bound_keeps_unmodified_walks_and_distinguishes_clear_misses():
    hit = dict(touch="0", clean="1")
    miss = dict(touch="0", clean="0")
    collision = dict(bend="0.0", touch="1", clean="0")
    case = dict(choice={"reveal": ""}, spinhold=collision, reveal=collision, stay=collision,
                cross=collision, straight=collision)
    result = report.alternatives(case, report.METHODS)
    assert result["touch_floor"] == result["unchanged_touch"] == 1 and not result["new_touch"]
    case.update(choice={"reveal": "-1"}, spinhold=miss, straight=miss)
    result = report.alternatives(case, report.METHODS)
    assert result["new_touch"] and result["clear_only"] and not result["touch_floor"]
    case["cross"] = hit
    result = report.alternatives(case, report.METHODS)
    assert result["rescued"] and result["cross_rescue"] and not result["clear_only"]


def test_identical_views_can_need_different_routes_without_a_missing_solution():
    def side(clean):
        return dict(history=(np.array([1., np.nan]),),
                    **{a: dict(arm=a, clean=str(int(a in clean))) for a in report.METHODS})

    left = side(["stay"])
    pair = report.paired(left, side(["cross"]), report.METHODS)
    assert pair["same"] and pair["conflict"] and not pair["missing"]
    pair = report.paired(left, side([]), report.METHODS)
    assert pair["missing"] == 1 and not pair["conflict"]
    pair = report.paired(left, side(["stay", "cross"]), report.METHODS)
    assert pair["common"] and pair["labels"] == "stay" and pair["stay"]
