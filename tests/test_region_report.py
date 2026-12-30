import numpy as np

from robot import region_report, return_scan
from spider import sonar_route


def rest(seconds, first_lower):
    row = dict(seed="310001", condition="ordinary", layout="chair", walk="b1", arm="region", stop="rest",
               first_scan=0, first_lower=first_lower, projected=1, hit=1)
    return row, np.zeros((25 * seconds, 4)), np.zeros(500 * (seconds + 4), int)


def test_rest_on_the_deadline_counts_a_later_contact_while_lowering():
    row, actions, hits = rest(24, 1)
    hits[-50:] = 1
    early = region_report.outcomes(row, actions, hits, 24)
    assert early["hit"] and not early["clean"]
    assert early["lower_touch"] and early["first_lower"] and early["contact_s"] == .1


def test_longer_walk_counts_only_actual_contact_before_the_deadline_and_no_future_hit():
    row, actions, hits = rest(25, 0)
    actions[25 * 23:25 * 24, 3] = 1
    row["first_scan"] = 1
    hits[500 * 24 - 1:500 * 24 + 50] = 1
    hits[-1] = 1
    early = region_report.outcomes(row, actions, hits, 24)
    assert early["stop"] == "cut" and early["touch"] and early["scan_touch"]
    assert early["contact_s"] == .002 and not early["lower_touch"]
    assert not early["hit"] and not early["projected"]
    final = region_report.outcomes(row, actions, hits, 40)
    assert final["lower_touch"] and final["hit"] and not final["clean"]


def test_turning_paths_and_turning_sites_give_the_same_minimum_for_an_oblique_detour():
    sites = np.array([[.86, .13, .3], [.57, .45, .3]])
    cost, _ = region_report.paths(1., sites)
    goal, bend, _, _ = return_scan.endpoint(1., sites, 8)
    assert goal > 1 and bend != 0.
    np.testing.assert_allclose(cost[goal, sonar_route.OFFSETS.index(bend)], cost.min())
