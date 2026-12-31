import numpy as np
import pytest

from robot import command_clock as clock


def test_poll_straddling_the_snapshot_preserves_both_clipped_sources_and_stale_values():
    polls = [dict(tick=5 * i, lo=i * .2, hi=i * .2 + .025, raw=r) for i, r in enumerate((4., 65.535, None, .5))]
    assert clock.sources(polls, .21, True, 4., 1.) == polls[:2]
    assert clock.sources(polls, .23, True, 4., 1.) == polls[1:2]
    assert clock.sources(polls, .48, False, .3, .3) == polls[2:3]
    with pytest.raises(ValueError, match="compatible"):
        clock.sources(polls, .48, True, .3, .3)
    with pytest.raises(ValueError, match="compatible"):
        clock.sources(polls, .48, False, .4, .3)


def test_bursts_split_on_failed_reads_and_count_whole_runs_not_decisions():
    reads = [dict(tick=k * 5, lo=k, hi=k + .01, raw=r)
             for k, r in enumerate((1., .4, .4, .6, .42, .7, .3, None, .4, .42))]
    replies = [dict(ticks=[k], request=t, fresh=True) for k, t in ((0, -.1), (5, 1.1), (10, 2.1), (45, 9.5))]
    runs = list(clock.bursts(reads, replies))
    assert [(r["length"], r["complete"], r["certain"]) for r in runs] == [
        (2, 1, 1), (1, 1, 0), (1, 0, 0), (2, 0, 1)]


def test_command_starts_on_first_gait_use_not_ack_or_repeat_and_rest_is_not_a_switch():
    old, new = [0., 0., 0.], [0., .2, .7]
    body = dict(began=10., log=[[k / 25 + .023, None, None, None, None, old if k < 9 else new] for k in range(60)])
    decisions = [dict(robot_clock=10.08 + i, sonar_fresh=True, reading=.8, command=a, lie=i == 2,
                      time=i, sent_time=i + .33) for i, a in enumerate((new, new, old))]
    rows = list(clock.commands(body, decisions))
    assert [r["status"] for r in rows] == ["switch", "same", "rest"]
    assert rows[0]["tick"] == 9 and rows[0]["ack"] == 11
    body["log"][41][-1] = old
    with pytest.raises(AssertionError):
        list(clock.commands(body, decisions))


def test_fixed_clock_excludes_both_members_and_separates_the_cold_start():
    rows = [dict(walk=w, decision=d, tick=10 + delay, now=10)
            for w, offsets in (("a1", (15, 17)), ("b1", (18, 19)), ("a2", (8, 1)), ("b2", (6, 3)))
            for d, delay in enumerate(offsets, 1)]
    clock.predict(rows)
    np.testing.assert_array_equal([r["fixed"] for r in rows[:4]], [17, 12, 17, 12])
