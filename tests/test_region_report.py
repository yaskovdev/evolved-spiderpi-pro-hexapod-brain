import numpy as np

from robot import bend_report, leg_report, region_report, return_scan
from spider import landing, sonar_route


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


def test_bend_comparison_includes_departure_but_not_true_echo_or_later_observations():
    actions = np.zeros((75, 4))
    actions[25:50, 3] = 1.
    sonar = np.zeros((16, 6))
    sonar[:, 4:] = 7.
    sonar[10, 3] = .5
    sonar[11:, 3] = .2
    decisions = np.zeros((3, 18))
    decisions[:, 0] = 25, 50, 75
    decisions[1, 11] = .8
    decisions[2, 11] = .7
    signals, views = bend_report.history(actions, sonar, decisions)
    np.testing.assert_array_equal(signals[:, -1], [0.] * 10 + [.5])
    np.testing.assert_array_equal(views[:, 11], [0., .8])


def test_contact_audit_uses_the_seeds_present_in_each_layout(tmp_path):
    q = np.zeros((101, 27))
    q[:, 3] = 1.
    rows = []
    for seed, layout in (("310000", "chair"), ("314000", "patch")):
        np.savez(tmp_path / f"ordinary-{layout}-{seed}.npz", still_q=q, still_action=np.empty((0, 4)),
                 still_decision=np.empty((0, 18)), still_touch=np.zeros(2000), still_belly=np.zeros(2000),
                 still_initial=np.zeros(2))
        rows.append(dict(seed=seed, layout=layout, condition="ordinary", arm="still", seconds=0., stop="still",
                         touch=0, obstacle="", contact_s=0., first_lower=0, first_scan=0, mat_cm=0., projected=0,
                         overlap_cm=100 * landing.DISC, loaded=0., hit=0, clean=0))
    leg_report.audit(rows, tmp_path)


def test_floor_comparison_counts_an_early_change_after_furniture_but_not_after_the_disc():
    from robot import slide_report

    old = dict(a_q=np.zeros((5, 27)), a_height_mm=np.zeros(80), a_action=np.zeros((4, 4)),
               a_signal=np.zeros((1, 6)), a_decision=np.empty((0, 18)), a_touch=np.zeros(80))
    old["a_touch"][10] = 1
    new = dict(old, a_q=np.zeros((5, 28)))
    new["a_q"][2, 0] = .05
    row = dict(disc_tick="40", arm="a", bottom_mm="0", lift_mm="0", layout="row")
    r = slide_report.prefix(old, new, row)
    assert r["early_body"] and not r["before_both"]
    assert not slide_report.prefix(old, new, dict(row, disc_tick="39"))["early"]
    old["a_touch"][:] = 0
    assert slide_report.prefix(old, new, row)["before_both"]
