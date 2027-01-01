import numpy as np
import pytest

from robot import cause_report, chair_room, chair_turn, chair_turn_audit, chair_turn_report, chair_turn_trial
from robot import return_scan
from spider import forage2d, world2d


def test_the_same_first_offset_is_widened_only_when_it_was_cut_from_a_sonar_detour():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    walls[-1, 2] = .72

    def bends():
        return [cause_report.replay(samples, walls, [1.4, 0.], chair_turn.Scan(arm, None))[1]
                for arm in ("joint", "wide", "level", "both")]

    assert bends() == [.24, .24, .24, .24]
    samples[-1, 3] = .5
    assert bends() == [.24, .48, .24, .48]


def test_a_wider_departure_can_reach_its_waypoint_even_when_joint_did_not():
    def execute(arm, seconds):
        assert arm != "level"
        return dict(sonar="-.48", bend="-.24" if arm == "joint" else "-.48", second="-.12",
                    handoff="" if arm == "joint" else "525", stop="near"), object()

    paths = chair_turn_trial.paths(execute)
    assert paths["level"]["short"][1] is paths["joint"]["short"][1]
    assert paths["both"]["short"][1] is not paths["wide"]["short"][1]


def test_a_different_order_at_the_cut_is_not_a_different_gait():
    def walk(n, direction):
        action = np.zeros((n, 4))
        action[27:, 2] = direction
        return dict(queue=np.array([[25, 27, 0., 0., direction, 0.]]), action=action, signal=np.zeros((6, 6)),
                    decision=np.array([[25, 0.]]), q=np.zeros((n + 1, 7)), touch=np.zeros(20 * n),
                    belly=np.zeros(20 * n), **dict.fromkeys(("feedback", "detection", "error", "views",
                                                            "delivered", "initial"), np.zeros((1, 2))))

    assert chair_turn_audit.prefix(walk(25, 1.), walk(25, -1.)) == dict(first_request=25, first_move=None)
    a, b = walk(28, 1.), walk(28, -1.)
    assert chair_turn_audit.prefix(a, b) == dict(first_request=25, first_move=27)
    b["action"][26, 2] = -1.
    with pytest.raises(ValueError, match="delivery"):
        chair_turn_audit.prefix(a, b)


@pytest.mark.parametrize("layout", ["left", "right"])
def test_contact_rows_follow_the_moved_chair_not_the_sign_of_the_command(layout):
    f = chair_room.Furniture(4599001, layout)
    other = chair_room.Furniture(4599001, "open")
    for i, (x, y) in enumerate(f.legs):
        place = chair_turn_report.place(layout, f"foot{i}")
        if y == other.legs[i, 1]:
            assert place == "opposite"
        else:
            assert place == ("first_row" if x < f.start["dx"] / 2 else "second_row")
