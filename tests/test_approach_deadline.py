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


def test_unfinished_scan_can_produce_a_first_route_but_straight_is_already_a_route():
    scanning = dict(mark_tick=62 * return_body.HZ, arm="region", goal=None, bend=None)
    detour = dict(scanning, goal=0, bend=-.36)
    study.check_choice(scanning, detour)
    with pytest.raises(ValueError, match="first route"):
        study.check_choice(dict(scanning, goal=0, bend=0.), detour)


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


def test_late_does_not_inherit_a_new_hit_or_an_old_forced_load_from_the_wrong_ending():
    from robot.approach_deadline_report import alternatives

    short = dict(room="centre", layout="left-block", seed="1", arm="straight", confirmed="1",
                 mark_tick="800", stop="timeout", digest="old", hit="0", any_load=1)
    new = dict(short, stop="rest", seconds="71", original="old", prefix="same", digest="long", hit="1",
               lowering_ms="1300", walking_ms="0", bend="0.0", obstacle="", touch="0")
    del new["any_load"]
    choices = alternatives(short, new)
    assert choices["late"] is short and choices["finish"]["hit"] == "1"
    short["mark_tick"] = new["mark_tick"] = "825"
    missed = alternatives(short, dict(new, hit="0", lowering_ms="0"))
    assert not missed["late"]["any_load"] and missed["short"]["any_load"]
    with pytest.raises(ValueError, match="missing"):
        alternatives(short, None)
