from types import SimpleNamespace

import numpy as np
import pytest

from robot import apartment, placement_audit, placement_report, placement_trial as trial, return_walk, watch_audit


def test_watch_applies_before_a_simulated_first_image(monkeypatch):
    monkeypatch.setattr(return_walk.return_scan, "clock", lambda *_: ([True], [0.]))
    room = SimpleNamespace(seed=1, outside=lambda p: p[0] > .5)
    body = SimpleNamespace(seconds=1, echo=lambda: 2., walk=lambda command: 0.,
                           m=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
                           d=SimpleNamespace(qpos=np.array([.51, 0., .15]), xmat=np.eye(3).reshape(1, 9)))
    stop, _, track = return_walk.drive(lambda n: None, room, body, "stock")
    assert stop == "edge" and len(track["action"]) == 1 and not len(track["decision"])


def test_short_capsule_has_the_same_axis_base_mass_and_inner_watch():
    args = dict(dx=-.9, dy=-.1, heading=160.), np.array([.7, -1.5]), .002, 3910000
    base = apartment.Apartment(*args, "pilot", "ordinary")
    short = trial.scene(*args, "short", "ordinary")
    np.testing.assert_array_equal(base.bounds, short.bounds)
    a, b = base.spec(), short.spec()
    full, cut = a.geom("claw").fromto, b.geom("claw").fromto
    np.testing.assert_array_equal(full[:3], cut[:3])
    assert full[3] - cut[3] == pytest.approx(.02)
    np.testing.assert_allclose(np.cross(full[3:] - full[:3], cut[3:] - cut[:3]), 0., atol=1e-14)
    np.testing.assert_array_equal(a.compile().body_mass, b.compile().body_mass)
    q = np.zeros((2, 3))
    q[1, 1] = .3
    watch_audit.boundary(q, "edge", args[1], args[2], base.initial_disc, "short")


def test_a_different_demand_before_first_contact_is_not_a_claw_effect():
    trace = dict(q=np.zeros((4, 3)), action=np.zeros((3, 4)), yaw=np.zeros(3), signal=np.ones((1, 6)),
                 queue=np.empty((0, 6)), decision=np.empty((0, 18)), touch=np.zeros(60), belly=np.zeros(60))
    trace["touch"][21] = 1
    other = dict(trace, action=trace["action"].copy(), touch=np.zeros(60))
    other["action"][2, 0] = 1
    placement_audit.before_touch(trace, other)
    other["action"][1, 0] = 1
    with pytest.raises(AssertionError):
        placement_audit.before_touch(trace, other)


def test_reposition_cannot_credit_two_improvements_available_only_on_the_same_draw():
    batch = []
    for i in range(4):
        row = dict(seed=trial.FIRST + i, touch=0, hit=0, clean=0, any_load=0, any_clean=0)
        batch.append(dict(stock=dict(row, touch=int(i == 0)), spinhold=dict(row, hit=int(i == 0))))
    pairs = list(placement_report.reposition(batch, "stock"))
    bounds = {r["metric"]: r for r in placement_report.opportunities(pairs)}
    assert bounds["touch"]["wins12"] == bounds["hit"]["wins12"] == 3
    assert not bounds["both"]["possible"]
    batch[1]["spinhold"]["hit"] = 1
    assert next(r for r in placement_report.reposition(batch, "stock") if r["metric"] == "both")["wins"] == 1
    with pytest.raises(ValueError, match="repeated"):
        list(placement_report.reposition(batch[:3] + batch[:1], "stock"))
