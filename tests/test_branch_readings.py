import numpy as np
import pytest

from robot import branch_audit, branch_comparison, branch_learning, branch_readings as readings
from robot import cause_report, rank_routes, return_body, return_scan
from spider import forage2d, world2d


def history():
    seconds = len(return_scan.LOOKS) + readings.DELAY
    reports = np.zeros((seconds * return_scan.RATE + 1, 4))
    reports[:, 3] = world2d.SONAR_MAX
    reports[-1 - readings.POLLS, 3] = .47
    views = np.zeros((seconds, 13))
    views[:, 0] = np.arange(1, seconds + 1) * return_body.HZ
    views[:, 4:11] = forage2d.WALL_REACH
    views[:, 11] = 1.
    return reports, views, np.zeros((seconds * return_body.HZ, 3))


def test_update_does_not_override_the_proposal_at_departure():
    reports, views, commands = history()
    start = reports[:-readings.POLLS], views[:-readings.DELAY], commands[:-readings.DELAY * return_body.HZ]
    expected = rank_routes.replay(start)
    scan = readings.Scan(None, 64, "update", lambda x: pytest.fail("prediction before the fork"))
    scan.records = [None] * (len(start[1]) - 1)
    _, bend = cause_report.replay(start[0][1:], start[1][:, 4:11], start[1][-1, 11:13], scan)
    assert bend == expected.original != 0.
    np.testing.assert_array_equal(scan.initial, expected.inputs)


def test_cutoff_includes_current_sensors_not_current_command_and_separates_presence():
    reports, views, commands = history()
    tick = int(views[-3, 0])

    def inputs():
        result = readings.replay((reports, views, commands), tick)
        return {m: readings.design(result, m) for m in readings.METHODS}

    def changed(a, b):
        return {m for m in a if not np.array_equal(a[m], b[m])}

    base = inputs()
    reports[-1, 3] = .18
    echo = inputs()
    assert changed(echo, base) == {"echo", "update"}
    assert np.count_nonzero(echo["echo"][0] != base["echo"][0]) == 2
    views[-1, 4] = .32
    sector = inputs()
    assert changed(sector, echo) == {"sectors", "update"}
    reports[-readings.POLLS, 3] = .28
    assert changed(inputs(), sector) == {"echo", "update"}
    views[-1, 11] -= .05
    assert changed(inputs(), base) == set(readings.METHODS) - {"scan"}
    with pytest.raises(ValueError, match="through the fork"):
        readings.replay((reports, views, np.vstack((commands, [0., 1., 0.]))), tick)


def test_duplicate_departure_frame_does_not_count_as_a_post_departure_view():
    reports, views, commands = history()
    views[-2] = views[-3]
    with pytest.raises(ValueError, match="through the fork"):
        readings.replay((reports, views, commands), int(views[-3, 0]))


def test_past_orders_and_odometry_are_independently_withheld_from_the_selector():
    reports, views, commands = history()
    tick = int(views[-3, 0])

    def designs():
        obs = readings.replay((reports, views, commands), tick)
        return {m: readings.design(obs, m) for m in readings.HISTORIES}

    def affected(before, after):
        return {m for m in before if not np.array_equal(before[m], after[m])}

    zero = designs()
    commands[tick:tick + return_body.HZ] = [.1, .2, -.1]
    commands[tick + return_body.HZ:] = [-.2, .1, .3]
    sent = designs()
    assert affected(zero, sent) == {"orders", "sent", "state", "update"}
    assert np.count_nonzero(sent["orders"][0] != zero["orders"][0]) == 6
    reports[-readings.POLLS:, :3] = [.2, .1, -.5]
    moved = designs()
    assert affected(sent, moved) == {"motion", "track", "state", "update"}
    assert np.count_nonzero(moved["motion"][0] != sent["motion"][0]) == 30
    views[-2, 11:13] = [.3, -.3]
    goal = designs()
    assert affected(moved, goal) == set(readings.HISTORIES)
    views[-1, 4] = .35
    reports[-1, 3] = .25
    assert affected(goal, designs()) == {"view", "sent", "track", "update"}


def test_back_uses_the_older_window_instead_of_copying_updated_values():
    reports, views, commands = history()
    reports[-readings.POLLS:, 3] = .31
    views[-2:, 4] = .46
    result = readings.replay((reports, views, commands), int(views[-3, 0]))
    reports[-readings.POLLS:, 3] = reports[-2 * readings.POLLS:-readings.POLLS, 3]
    views[-2:, 4:11] = views[-4:-2, 4:11]
    copied = readings.replay((reports, views, commands), int(views[-3, 0]))
    np.testing.assert_array_equal(readings.design(result, "back"), readings.design(copied, "update"))


def test_all_occupied_flanks_and_streams_of_a_draw_are_excluded_from_its_fit():
    keys = [("gate", "left-native", 4), ("centre", "right-block", 2),
            ("centre", "right-block", 4), ("gate", "right-native", 3)]
    assignment = {2: 1, 3: 1, 4: 0}
    train, held = branch_learning.split(keys, 0, assignment)
    assert [k[2] for k, use in zip(keys, train, strict=True) if use] == [2, 3]
    assert [k[2] for k, use in zip(keys, held, strict=True) if use] == [4, 4]
    with pytest.raises(ValueError, match="empty fit"):
        branch_learning.split(keys, 0, dict.fromkeys(assignment, 0))


def test_independent_choice_rejects_a_clean_gain_at_the_expense_of_another_outcome():
    scores = np.tile([.6, .6, .4, .8], (len(rank_routes.MENU), 1))
    scores[1:5] = [[.6, .8, .59, .9], [.8, .5, .49, .9], [.8, .6, .58, .7], [.8, .7, .4, .9]]
    assert branch_audit.choose(scores) == 0
    scores[5:7] = [.7, .6, .45, .8]
    assert branch_audit.choose(scores) == 5
    assert rank_routes.select(scores) == rank_routes.MENU[5]


def test_error_averages_both_good_and_bad_options_including_the_original():
    strike = dict(touch=1, hit=1, clean=0, any_load=1)
    good = dict(touch=0, hit=1, clean=1, any_load=1)
    scores = np.array([[[.8, .7, .6, .8], [.9, .8, .4, .9]]])
    np.testing.assert_allclose(branch_comparison.errors([strike, good], scores), [[.325, .36]])


def test_gains_include_a_clear_miss_and_extra_time_when_both_choices_strike():
    strike = dict(touch=1, hit=0, clean=0, any_load=0, any_clean=0, contact_s=2.)
    stop = dict(strike, touch=0, contact_s=0.)
    good = dict(stop, hit=1, clean=1, any_load=1, any_clean=1)
    rows = [dict(fork=dict(fresh=1, joint=1, joint_new=0, strike=1), state=strike, update=update)
            for update in (stop, good, dict(strike, contact_s=9.))]
    table = list(branch_comparison.changes({("both-native", "gate"): rows}, ["state"]))
    result, = [r for r in table if r["subset"] == "joint"]
    assert (result["lost_touch"], result["touch_to_clean"], result["added_clean"]) == (2, 1, 1)
    assert result["touch_to_touch_seconds"] == 7.
    assert result["added_contact_s"] - result["lost_contact_s"] == 3.


def test_distinct_orders_can_produce_the_same_walk_or_diverge_on_the_same_tick():
    left = dict(arm="2-taper+12", digest="a", change_tick="350", seconds="20", overlap_cm="1.1",
                mat_cm="0", bottom_mm="1", lift_mm="2", walking_ms="0", lowering_ms="0", contact_s="0")
    other = dict(left, arm="2-hold+24")
    assert not branch_comparison.different_motion(left, other)
    right = dict(other, digest="b")
    assert branch_comparison.different_motion(left, dict(right, change_tick="375"))
    assert branch_comparison.different_motion(left, dict(right, overlap_cm="1.2"))
    with pytest.raises(ValueError, match="physical witness"):
        branch_comparison.different_motion(left, right)
