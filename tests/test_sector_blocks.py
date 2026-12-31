from types import SimpleNamespace

import numpy as np
import pytest

from robot import sector_audit, sector_blocks, sector_report, sector_trial


def test_complete_vectors_are_reordered_only_within_each_donors_four_consecutive_decisions(monkeypatch):
    bank = {"short": np.arange(28).reshape(4, 7), "long": np.arange(100, 198).reshape(14, 7)}
    monkeypatch.setattr(sector_blocks, "library", lambda _: bank)
    sequences = sector_blocks.sequences(None, 583)
    for i in range(0, 40, 4):
        block, shuffle = (sequences[key][i:i + 4] for key in ("block", "shuffle"))
        assert any(np.array_equal(block, x[j:j + 4]) for x in bank.values() for j in range(len(x) - 3))
        assert sorted(map(tuple, shuffle)) == sorted(map(tuple, block))
    assert not np.array_equal(sequences["block"], sequences["shuffle"])


def test_the_same_delayed_mat_gets_through_including_when_all_ranges_are_lost():
    walls = np.array([[.72, .2, .4, 1.3, 2., 1.6, .6]])
    bank = {"block": np.array([[2.] * 7, [.7] * 7]), "shuffle": np.array([[.7] * 7, [2.] * 7])}
    mat = (np.array([True]), np.array([.15]), np.array([1.2]))
    for stream in sector_blocks.STREAMS:
        room = SimpleNamespace(capture=lambda t, f: (walls, *mat))
        sector_blocks.inject(room, stream, bank)
        for t in (0, 1):
            ranges, *goal = room.capture(t, None)
            assert all(a is b for a, b in zip(goal, mat, strict=True))
            clipped = stream == "block" and t == 1 or stream == "shuffle" and t == 0
            expected = np.minimum(walls, .7) if clipped else walls
            np.testing.assert_array_equal(ranges, np.full_like(walls, 2.) if stream == "max" else expected)
    assert walls[0, 4] == 2. and walls[0, 0] == .72


def test_contact_may_start_before_a_command_but_not_as_a_result_of_a_later_report():
    a = dict(q=np.zeros((51, 27)), action=np.zeros((50, 4)), decision=np.zeros((2, 18)),
             signal=np.zeros((11, 6)), detection=np.zeros((2, 9)), initial=np.zeros(2),
             touch=np.zeros(1000), belly=np.zeros(1000))
    a["decision"][:, 0] = [25., 50.]
    b = {k: v.copy() for k, v in a.items()}
    b["decision"][1, 4] = .55
    b["action"][25:, 0] = .6
    row = dict(stop="timeout")
    with pytest.raises(ValueError, match="without a changed report"):
        sector_audit.prefix(a, b, row, row)
    b["decision"][0, 4] = .5
    event = sector_audit.prefix(a, b, row, row)
    assert event["first_read"] == event["first_action"] == 25 and event["before_contact"]
    a["touch"][499] = b["touch"][499] = 1
    assert not sector_audit.prefix(a, b, row, row)["before_contact"]
    b["detection"][0, 1] = .25
    with pytest.raises(AssertionError):
        sector_audit.prefix(a, b, row, row)


def test_a_repeat_across_a_splice_is_not_counted_as_a_repeat_in_the_recording():
    frames = np.full((8, 7), 2.)
    frames[2:5, 1] = .7
    frames[4, 3] = .5
    row, = sector_report.exposure({sector_trial.FIRST: {"block": frames}})
    assert row["near"] == 4 and row["within"] == row["between"] == 1
