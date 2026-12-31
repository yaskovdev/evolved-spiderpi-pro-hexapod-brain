from types import SimpleNamespace

import numpy as np
import pytest

from robot import peer_report, peer_route, rank_routes, return_scan
from spider import belief_step, forage2d, world2d


def probe(monkeypatch, first, *, step, read):
    choices = iter((first, "taper+24"))

    def predict(x):
        scores = np.zeros((len(x), 4))
        scores[rank_routes.MENU.index(next(choices))] = 1.
        return scores

    mark = np.array([[1.2, 0.]])
    monkeypatch.setattr(belief_step, "confirmed", lambda _: (mark, None))
    monkeypatch.setattr(belief_step, "relative_marks", lambda _: (mark, None))
    scan = peer_route.Scan((.188, .16, .088), predict, step=step, read=read)
    actions = []
    for t in range(11):
        if t and scan.records[-1]["scan"][0]:
            scan.buffer.extend([(0., 0., 0., .48 if t <= 5 else world2d.SONAR_MAX)] * return_scan.RATE)
        o = dict(walls=np.full((1, 7), forage2d.WALL_REACH), alive=np.ones(1, bool), heading=np.zeros(1),
                 pos=np.zeros((1, 2)), reading=np.array([world2d.SONAR_MAX]), sonar_fresh=np.ones(1, bool))
        action, _ = scan.decide(o, SimpleNamespace(memory=None), np.zeros((1, 3)), np.zeros((1, 4)))
        actions.append(action[0])
    return scan, np.array(actions)


@pytest.mark.parametrize("first, side", [("wide-60", -1), ("wide+84", 1)])
def test_probe_mirrors_the_plan_and_read_only_changes_motion_after_all_reports(monkeypatch, first, side):
    kept, step = probe(monkeypatch, first, step=True, read=False)
    read, other = probe(monkeypatch, first, step=True, read=True)
    turn, yaw = probe(monkeypatch, first, step=False, read=True)
    np.testing.assert_array_equal(step[:10], other[:10])
    np.testing.assert_array_equal(step[:10, :2], yaw[:10, :2])
    np.testing.assert_array_equal(step[5:10, 2], side * np.array([.5, .5, -.5, -.5, 0.]))
    assert side * step[6, 0] > 0. and side * step[8, 0] < 0.
    assert not yaw[:10, 1:].any() and not step[:10, 1].any()
    assert kept.choice == first and kept.goal == kept.first_goal and kept.second_fraction == 1.
    assert read.choice == turn.choice == "taper+24" and read.second_fraction == .5
    assert read.used == 0 and len(read.buffer) == return_scan.BLOCK
    assert not np.array_equal(step[10], other[10])


def test_no_second_sweep_for_a_narrow_plan(monkeypatch):
    scan, actions = probe(monkeypatch, "hold-48", step=True, read=True)
    assert scan.begin is None and scan.choice == "hold-48"
    assert not any(r["scan"][0] for r in scan.records[5:])
    assert actions[5, 2] < 0.


def test_identical_first_views_only_count_as_resolved_if_information_precedes_contact():
    keys = [("view-mid-both", side + "-block", 1) for side in ("left", "right")]
    a, b = keys
    rows = [dict(condition=c, layout=l, seed=s, goal="0", bend=".84", second=".84", first_s="")
            for c, l, s in keys]
    observations = (np.zeros((11, 4)), np.zeros((2, 13)), np.zeros((50, 3)))
    other = tuple(x.copy() for x in observations)
    other[0][6, -1] = .31
    histories = {"first": dict.fromkeys(keys, observations), "peer": {a: observations, b: other}}
    rows[1].update(bend="-.84", second="-.84", first_s="1.198")
    late = peer_report.reveal(*rows, histories, "peer")
    assert late["same_first"] and late["both_probed"] and not late["early"] and not late["split_plan"]
    rows[1]["first_s"] = "1.2"
    early = peer_report.reveal(*rows, histories, "peer")
    assert early["early"] and early["split_plan"]
    histories["peer"][b] = observations
    with pytest.raises(ValueError, match="identical"):
        peer_report.reveal(*rows, histories, "peer")


def test_if_a_step_alone_rescues_the_landing_do_not_credit_the_new_decision():
    g = {"turn-keep": dict(clean=0), "turn-read": dict(clean=0),
         "peer-keep": dict(clean=1), "peer-read": dict(clean=1)}
    peer_report.gains(g, ["clean"])
    assert g["peer-gain"]["clean"] - g["turn-gain"]["clean"] == 0
    g["turn-read"]["clean"] = 1
    peer_report.gains(g, ["clean"])
    assert g["peer-gain"]["clean"] - g["turn-gain"]["clean"] == -1
