from types import SimpleNamespace

import numpy as np
import pytest

from robot import client_trial, delivery_trial, late_command, return_walk
from spider import world2d


@pytest.mark.parametrize("old", [False, True])
def test_previous_poll_is_not_previous_good_echo_and_never_delays_braking(monkeypatch, old):
    good = np.ones(16, bool)
    good[4] = False
    monkeypatch.setattr(return_walk.return_scan, "clock", lambda *_: (good, np.zeros(16)))
    monkeypatch.setattr(return_walk.belief_step, "confirmed", lambda _: (np.zeros((1, 2)), None))
    monkeypatch.setattr(return_walk.belief_rest, "options", lambda *_: {"choice": [False]})
    echoes = iter([.9] * 5 + [.7] * 4 + [.6, .18])
    body = SimpleNamespace(seconds=3, echo=lambda: next(echoes), walk=lambda _: .01, frames=[],
                           m=SimpleNamespace(body=lambda _: SimpleNamespace(id=0)),
                           d=SimpleNamespace(qpos=np.array([0., 0., .15]), xmat=np.eye(3).reshape(1, 9)))
    room = SimpleNamespace(seed=1, old_echo=old,
                           capture=lambda *_: (np.ones((1, 7)), np.zeros(1, bool), np.zeros(1), np.zeros(1)))
    seen = []

    class Teacher:
        memory = None
        previous = np.zeros((1, 3))
        command = np.array([[0., .4, 0., 0.]])

        def __call__(self, observation):
            seen.append(observation["reading"][0])
            return self.command

    scan = SimpleNamespace(decide=lambda *args: (args[-1][:, :3], None), records=[{"scan": [True]}],
                           buffer=delivery_trial.Last())
    stop, _, trace = return_walk.drive(lambda n: Teacher(), room, body, "region", scan=scan,
                                       dispatch=late_command.Dispatch("usual"))
    assert stop == "near" and len(trace["action"]) == 50
    assert seen == [world2d.SONAR_MAX if old else .7]
    assert len(scan.buffer) == 5
    assert np.isnan(np.array(scan.buffer)[:4, :3]).all()
    np.testing.assert_array_equal(scan.buffer[-1][:3], trace["signal"][-1, :3])
    assert scan.buffer[-1][3] == (.6 if old else .18)
    assert trace["signal"][-1, 3] == .18


def test_sector_tape_keeps_whole_frames_and_holds_out_both_walks():
    bank = {name: np.arange(56).reshape(8, 7) + 100 * j for j, name in enumerate(("a1", "b1", "a2", "b2"))}
    tape, sources = client_trial.blocks(bank, "b1", 12)
    extended, more = client_trial.blocks(bank, "b1", 12, seconds=40)
    np.testing.assert_array_equal(tape, extended[:24])
    assert sources == more[:6] and len(more) == 10
    for r, chunk in zip(sources, np.split(tape, 6), strict=True):
        assert r["walk"] in ("a2", "b2")
        first = r["first"] - 1
        np.testing.assert_array_equal(chunk, bank[r["walk"]][first:first + 4])


@pytest.mark.parametrize("mark, end", [(1, 40), (24, 40), (25, 24), (None, 24)])
def test_extend_only_for_a_confirmation_by_the_last_search_decision(monkeypatch, mark, end):
    monkeypatch.setattr(return_walk.return_scan, "clock", lambda *_: (np.ones(201, bool), np.zeros(201)))
    monkeypatch.setattr(return_walk.belief_rest, "options", lambda *_: {"choice": [False]})
    monkeypatch.setattr(return_walk.belief_return, "sent", lambda *_: None)
    monkeypatch.setattr(return_walk.belief_step, "confirmed",
                        lambda t: (np.full((1, 2), .4 if t == mark else np.nan), None))
    body = SimpleNamespace(seconds=40, echo=lambda: 1., walk=lambda _: 0., frames=[],
                           m=SimpleNamespace(body=lambda _: SimpleNamespace(id=0)),
                           d=SimpleNamespace(qpos=np.array([0., 0., .15]), xmat=np.eye(3).reshape(1, 9)))
    room = SimpleNamespace(seed=1, capture=lambda *_: (np.ones((1, 7)), np.ones(1, bool), np.zeros(1), np.ones(1)))

    class Teacher:
        previous = np.zeros((1, 3))
        memory = 0

        def __call__(self, observation):
            self.memory += 1
            return np.zeros((1, 4))

    scan = SimpleNamespace(decide=lambda *args: (args[-1][:, :3], None), records=[{"scan": [False]}])
    dispatch = late_command.Dispatch("usual")
    stop, _, track = return_walk.drive(lambda n: Teacher(), room, body, "region", scan=scan,
                                       dispatch=dispatch, search_limit=24)
    assert stop == "timeout" and len(track["action"]) == end * return_walk.HZ
    assert len(dispatch.log) == len(track["decision"]) == end
    assert track["decision"][:, 1].all()


def test_a_changed_report_allows_a_new_demand_but_not_a_different_exposure():
    a = dict(action=np.zeros((60, 4)), q=np.zeros((61, 3)), yaw=np.zeros(60), signal=np.ones((13, 6)),
             decision=np.zeros((2, 18)), queue=np.zeros((2, 6)), detection=np.zeros((2, 9)), error=np.zeros((2, 2)),
             touch=np.zeros(1200), belly=np.zeros(1200))
    a["signal"][9, 3] = .42
    b = {k: v.copy() for k, v in a.items()}
    b["queue"][1, 3] = .3
    b["action"][52:, 1] = .3
    settings = ("last", "native"), ("old", "native")
    assert client_trial.prefix(a, b, *settings) == 50
    b["decision"][1, 1] = 1.
    with pytest.raises(AssertionError):
        client_trial.prefix(a, b, *settings)
