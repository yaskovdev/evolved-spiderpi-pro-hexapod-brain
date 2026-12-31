import numpy as np
import pytest

from robot import late_audit, late_command, watch_audit, watch_report


def test_exit_ends_the_gait_before_a_pending_rest_and_the_next_echo():
    dispatch = late_command.Dispatch("usual")
    step = np.array([0., .5, 0.])
    dispatch.post(0, step, False)
    action = [dispatch.current(t) for t in range(25)]
    dispatch.post(25, step, True)
    action.append(dispatch.current(25))
    track = dict(action=np.column_stack((action, np.zeros(26))), signal=np.ones((6, 6)),
                 queue=np.array(dispatch.log), decision=np.array([[0, 0], [25, 0]]))
    row = dict(stop="edge", event="", pending="1")
    requested = late_audit.queue("usual", row, track, first_view=True)
    assert requested[0, 1] == .5 and requested[25, 1] == 0.
    np.testing.assert_array_equal(track["action"][:8, 1], 0.)
    np.testing.assert_array_equal(track["action"][8:, 1], .5)
    earlier = dict(track, action=track["action"][:25], signal=track["signal"][:5])
    with pytest.raises(ValueError, match="decision count"):
        late_audit.queue("usual", row, earlier, first_view=True)
    earlier.update(queue=earlier["queue"][:1], decision=earlier["decision"][:1])
    late_audit.queue("usual", dict(row, pending="0"), earlier, first_view=True)


@pytest.mark.parametrize("exit_tick", [26, 27])
def test_cut_comparison_requires_the_same_rest_request_not_later_acceptance(exit_tick):
    q = np.array([[0, 8, 0, 1, 0, 0], [25, 27, 0, 0, 0, 1]])
    full = dict(action=np.zeros((27, 4)), queue=q, decision=np.array([[0, 1, 0], [25, 1, 1]]))
    cut = dict(full, action=full["action"][:exit_tick], decision=np.array([[0, 1, 0], [25, 1, 0]]))
    watch_audit.compare(full, cut, False)
    with pytest.raises(AssertionError):
        watch_audit.compare(full, dict(cut, decision=np.array([[0, 1, 0], [25, 0, 0]])), False)
    with pytest.raises(AssertionError):
        watch_audit.compare(full, dict(cut, queue=q * [1, 1, 1, 1, 1, 0]), False)
    with pytest.raises((AssertionError, ValueError)):
        watch_audit.compare(full, cut, True)


def test_pilot_watch_checks_the_clipped_rectangle_and_first_crossing():
    disc = np.array([.8, -1.4])
    q = np.array([[0., 0.], [0., .1], [0., .25]])
    watch_audit.boundary(q, "edge", disc, .002, np.zeros(2), "pilot")
    watch_audit.boundary(q, "rest", disc, .002, np.zeros(2), "patch")
    with pytest.raises(ValueError, match="boundary"):
        watch_audit.boundary(q[[0, 2, 1]], "edge", disc, .002, np.zeros(2), "pilot")
    # Beyond the survey, even though inside the watch's horizontal limits.
    watch_audit.boundary(np.array([[0., 0.], [1.4, 0.]]), "edge", disc, .002, np.zeros(2), "pilot")


def test_reposition_pairs_cross_both_orders_and_do_not_multiply_the_number_of_placements():
    groups = []
    for i in range(1, 7):
        for side in "ab":
            for repeat in range(4):
                row = dict(walk=f"{side}{i}", touch=0, hit=0, clean=0, any_load=0, any_clean=0)
                stock = dict(row, touch=int(side == "a" and repeat == 0))
                hit = int(side == "b" and repeat == 1)
                spin = dict(row, hit=hit, clean=hit, any_load=hit, any_clean=hit)
                groups.append(dict(stock=stock, spinhold=spin))
    rows = list(watch_report.reposition(groups, "stock"))
    totals = {r["metric"]: r for r in watch_report.attainable(rows)}
    assert totals["touch"]["possible"] == 6
    assert totals["touch"]["average_wins"] == 6 / 8
    assert totals["touch"]["optimistic_two_sided"] == .03125
    assert totals["both"]["average_wins"] == 6 / 32
    groups.pop()
    with pytest.raises(ValueError, match="six pairs"):
        list(watch_report.reposition(groups, "stock"))
