import numpy as np
import pytest

from robot import cause_report, menu_report, residual_report, return_scan, route_menu
from spider import forage2d, sonar_route, world2d


def test_both_rules_recover_a_common_path_overlooked_by_the_first_proposal():
    costs = np.array([[5., 1., 3., 9.], [6., 9., 4., 2.]])
    assert route_menu.select(costs) == dict(default=2, regret=2)
    np.testing.assert_equal(route_menu.select(costs + [[20.], [2.]]), route_menu.select(costs))
    assert route_menu.select(costs[[1, 1, 0]]) == route_menu.select(costs)


def test_regret_can_trade_a_loss_for_a_larger_gain_but_default_requires_strict_improvement():
    costs = np.array([[6., 1., 1.], [2., 3., 2.]])
    assert route_menu.select(costs) == dict(default=0, regret=2)
    costs[1, 2] = 3.
    assert route_menu.select(costs) == dict(default=0, regret=1)


def test_a_straight_first_choice_still_gets_all_costs_and_the_original_goal():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    scan, bend = cause_report.replay(samples, walls, [1., 0.], route_menu.Scan("regret", None))
    assert not bend and not scan.goal
    assert scan.table.shape == (10, len(sonar_route.OFFSETS))
    np.testing.assert_array_equal(scan.table, np.broadcast_to(scan.costs, scan.table.shape))


def test_a_diagnostic_route_cannot_fill_in_for_a_missing_choice():
    costs = np.full((10, len(sonar_route.OFFSETS)), 9.)
    costs[:, 0] = 4.
    costs[:, 1] = 1.
    costs[1, 1] = 7.
    costs[:, 2] = 2.
    common = {k: "0" for k in ("walk", "goal", "scan_s", "used", "gap", "intrusion_cm", "distance",
                               "heading", "offset", "hidden", "ghost", "floor", "echo")}
    group = {a: dict(common, arm=a, bend=".12" if a == "memory" else "0.0")
             for a in ("simple", "memory", "centre", "spread")}
    with pytest.raises(ValueError, match="wrong set"):
        menu_report.expand(group, costs, [], False)
    other = dict(common, arm="path2", bend="-.12", clean="1")
    with pytest.raises(ValueError, match="wrong set"):
        menu_report.expand(group, costs, [other], True)
    menu_report.expand(group, costs, [other], False)
    assert group["default"]["selected"] == group["regret"]["selected"] == "path2"


def test_support_is_relative_to_a_bent_spread_and_ties_keep_it():
    table = np.array([[9., 2., 3.], [9., 8., 4.]])
    choices, delta = route_menu.supported(table, np.array([1., 5., 5.]))
    assert choices == dict(full=1, core=2, residual=1)
    np.testing.assert_array_equal(delta, [1., -4., 0.])


def test_residual_questions_a_switch_but_does_not_plan_through_erased_returns():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    walls[-1, 2:4] = .76
    scan, bend = cause_report.replay(samples, walls, [1.30, 0.], route_menu.Scan("residual", None))
    assert scan.choices["core"] and not bend
    assert scan.omit[0].sum() == 1 and scan.omit.any(axis=0).sum() == 2
    walls[-1, 4] = .76
    scan, bend = cause_report.replay(samples, walls, [1.30, 0.], route_menu.Scan("residual", None))
    assert scan.omit.sum(axis=(1, 2)).max() == 2 and scan.omit.any(axis=0).sum() == 3
    assert scan.residual.argmin() == 0 and bend
    assert np.all(walls[-1, 2:5] == .76)


def test_uniform_acceptance_uses_only_disagreements_and_counts_a_rescue_once():
    def pair(index, accepted, clean):
        spread = dict(bend="0", touch="1", hit="0", clean="0", contact_s="4")
        regret = dict(bend=str(index), touch=str(1 - clean), hit=str(clean), clean=str(clean), contact_s="0")
        return dict(spread=spread, regret=regret, residual=dict(selected="regret" if accepted else "spread"))

    result = residual_report.adoption([pair(1, True, 1), pair(2, False, 0), pair(0, False, 0)], "residual")
    assert result["kept"] == result["rescues"] == 1
    assert result["net_clean"] == 1 and result["uniform_clean"] == .5
    assert result["net_touch"] == -1 and result["uniform_touch"] == -.5
    assert residual_report.adoption([pair(0, False, 0)], "residual")["uniform_hit"] == 0.
