import numpy as np
import pytest

from robot import four_post_report as report, four_post_trial as trial, turn_back_report
from spider import landing


def test_new_draws_only_move_the_far_row_and_leave_the_loose_disc_clear():
    for seed in range(trial.FIRST, trial.FIRST + trial.COUNT):
        start, seat, misses, ghost = trial.draw(seed, "seat")
        other, aisle, masked, wall = trial.draw(seed, "aisle")
        assert start == other and ghost == wall and seat[:2] == aisle[:2]
        np.testing.assert_array_equal(misses, masked)
        for row, direction, lo, hi in ((seat, 1, .34, .45), (aisle, -1, .68, .89)):
            (x, y), (u, v), (a, b), (c, d) = row
            assert x == a and u == c and y == v and b == d and .28 <= u - x <= .40
            assert np.sign(y * b) == direction and lo <= abs(b - y) <= hi
            assert np.min(np.linalg.norm(np.array(row) - [start["dx"], 0.], axis=1)) > landing.DISC + .025
    with pytest.raises(ValueError):
        trial.draw(trial.FIRST - 1, "seat")


def test_handoff_rotates_the_rim_offset_from_the_departure_axis_only_once():
    trace = dict(action=np.zeros((100, 4)), decision=np.zeros((3, 18)), signal=np.zeros((21, 6)))
    trace["action"][:25, 3] = 1.
    trace["decision"][:, 0] = [25, 50, 75]
    # Depart along the local x axis. Goal 3 is 12 cm left of the disc centre.
    aim = 1 + .12j
    remaining = .75 * aim - .24j * aim / abs(aim) - .12j
    trace["signal"][:, 2] = .35
    trace["signal"][10:, 2] += np.pi / 2
    trace["decision"][:, 11:13] = [[1., 0.], [0., -1.], [remaining.imag, -remaining.real]]
    assert turn_back_report.handoff(trace, .24, 3) == 75
    assert turn_back_report.handoff(trace, .24, 7) is None
    trace["decision"][-1, -2] = 1.
    assert turn_back_report.handoff(trace, .24, 3) is None


def test_a_waypoint_reached_while_braking_is_not_an_executed_turn():
    ref = dict(action=np.zeros((75, 4)), decision=np.zeros((3, 18)), signal=np.zeros((16, 6)),
               q=np.zeros((76, 3)), touch=np.zeros(1500), belly=np.zeros(1500))
    alt = {k: v.copy() for k, v in ref.items()}
    assert report.change(ref, alt, 25) is None
    alt["action"][50:, 2] = -.5
    assert report.change(ref, alt, 25) == 50
    with pytest.raises(ValueError, match="before"):
        report.change(ref, alt, 75)
    row = dict(handoff="25", touch="1", first_s="1.852")
    assert report.timing(row, row, "50")["late"]
    with pytest.raises(ValueError, match="earlier contact"):
        report.timing(row, dict(row, touch="0"), "50")
    row["first_s"] = "2.002"
    timing = report.timing(row, dict(row, touch="0"), "50")
    assert timing["removed"] and timing["before"] and timing["lead_s"] == .002
