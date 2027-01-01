from types import SimpleNamespace

import numpy as np
import pytest

from robot import target_search, yaw_loss, yaw_loss_audit


def test_turn_loss_uses_wrapped_yaw_at_exposure_and_never_changes_sectors():
    frame = np.ones((1, 7)), np.array([True]), np.array([.08]), np.array([.91])
    room = SimpleNamespace(seed=1, camera_delay=[0, 7], capture=lambda *_: frame)
    q = np.zeros((51, 7))
    yaw = np.radians(np.r_[np.zeros(25), 90., np.full(15, 175.), np.full(10, 185.)])
    q[:, 3], q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    camera = yaw_loss.Camera(room, "strong")
    assert camera(0, q[:26])[1][0]
    walls, seen, bearing, distance = camera(1, q)
    assert not (seen[0] or bearing[0] or distance[0])
    np.testing.assert_array_equal(walls, np.ones((1, 7)))
    assert frame[1][0] and camera.log[1][1] == pytest.approx(50.)
    d = np.array([[25, 1, .08, .91], [50, 0, 0, 0]])
    original = yaw_loss_audit.original(dict(q=q, decision=d), np.array(camera.log), 1, np.array([0, 7]), "strong")
    np.testing.assert_array_equal(original[1], [50, 1, .08, .91])


@pytest.mark.parametrize("arm,expected", [("glide", [.8, .4, .4, .4, .8]), ("pause", [.8, .8, 0., .8, .8])])
def test_only_modify_search_between_refused_translation_and_confirmation(monkeypatch, arm, expected):
    def parent(self, o, *args):
        if o == 1:
            self.trigger = 1
        if o == 4:
            self.start[0] = 4
        return np.array([[.8, 0., 0.]]), None

    monkeypatch.setattr(target_search.BeforeMark, "decide", parent)
    policy = yaw_loss.Scan(arm, None)
    turns = [policy.decide(i, None, None, np.zeros((1, 4)))[0][0, 0] for i in range(5)]
    assert turns == expected


def test_report_resamples_both_noise_draws_of_a_placement_together():
    from robot import client_report, phase_report, placement_trial

    def pair(cell, old, new):
        row = dict.fromkeys(client_report.METRICS, "0")
        row.update(stop="near", cell=str(cell), seconds="5")
        return dict(spin=dict(row, confirmed=old), pause=dict(row, confirmed=new))

    batch = [pair(0, "1", "0"), pair(0, "0", "1"), pair(1, "0", "1"), pair(1, "0", "1")]
    weights = np.eye(2, len(placement_trial.CELLS)) * 2
    rows = phase_report.intervals(batch, "spin", "pause", weights, extra=("confirmed",))
    result, = [r for r in rows if r["metric"] == "confirmed"]
    assert result["net"] == 2
    assert (result["low"], result["high"]) == pytest.approx((.1, 3.9))
