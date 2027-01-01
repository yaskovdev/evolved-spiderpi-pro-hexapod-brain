import numpy as np
import pytest

from robot import recorded_copy


def test_same_sent_order_can_change_both_the_proposal_and_the_previous_order():
    first = dict(ack=3, tick=1, status="switch", turn=0., forward=0., side=1., proposed_f=1., proposed_s=0.)
    repeat = dict(first, ack=6, tick=None, status="same", proposed_f=-1.)
    rest = dict(first, ack=8, tick=None, status="rest")
    tape = recorded_copy.copies([first, repeat, rest], 10)
    assert not tape["copy"][:3].any() and not tape["prior"][:6].any()
    np.testing.assert_array_equal(tape["copy"][3:8, 2], 1.)
    np.testing.assert_array_equal(tape["prior"][6:8, 2], 1.)
    np.testing.assert_array_equal(tape["intent"][3:8, 1], [1., 1., 1., -1., -1.])
    assert not any(v[8:].any() for v in tape.values())


def test_copy_ignores_the_unobserved_gait_switch_but_the_audit_checks_it():
    first = dict(ack=4, tick=2, status="switch", turn=0., forward=1., side=0., proposed_f=1., proposed_s=0.)
    values = dict(command=np.zeros((8, 3)), yaw_rate=np.full(8, 30.))
    values["command"][2:, 1] = 1.
    paths, changed = recorded_copy.paths([first], values)
    assert not changed.any() and not paths["zero"][:, :2].any()
    assert paths["gait"][4, 0] > paths["copy"][4, 0] == 0.
    assert paths["copy"][5, 0] > 0. and paths["zero"][5, 2] > 0.
    with pytest.raises(AssertionError):
        recorded_copy.paths([dict(first, tick=1)], values)
