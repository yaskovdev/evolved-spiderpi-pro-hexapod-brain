import numpy as np
import pytest

from robot import approach_deadline as study, return_body


def test_extension_uses_the_first_confirmed_target_by_the_old_deadline():
    for second, late in ((32, False), (33, True), (64, True)):
        mark = str(second * return_body.HZ)
        assert study.allowed("late", mark) == late
        assert study.allowed("finish", mark)
        assert not study.allowed("short", mark)
    assert not study.allowed("finish", "")
    assert not study.needed(dict(mark_tick="1000", stop="near"))
    with pytest.raises(ValueError, match="outside"):
        study.allowed("late", 65 * return_body.HZ)


def test_old_lowering_is_not_a_continuation_but_the_last_standing_pose_and_contact_must_match():
    old = dict(action=np.zeros((2, 4)), q=np.zeros((4, 3)), touch=np.zeros(60))
    new = {k: v.copy() for k, v in old.items()}
    old["touch"][40] = 1
    old["q"][3] = 1.
    study.prefix(old, new)
    new["q"][2] = .1
    with pytest.raises(AssertionError, match="q"):
        study.prefix(old, new)
    new["q"][2] = 0.
    new["touch"][39] = 1
    with pytest.raises(AssertionError, match="touch"):
        study.prefix(old, new)
