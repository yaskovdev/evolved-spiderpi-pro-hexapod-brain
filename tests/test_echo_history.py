import json
import math

import pytest

from robot import echo_history as history
from robot import echo_history_report as report


def test_overflow_counts_failed_reads_and_repeating_a_reply_cannot_count_it_twice():
    stream = history.History(2)
    for t, value in enumerate((.8, .5, None, .5)):
        stream.append(t, 0., value)
    packet = stream.reply(1)
    cursor, dropped, polls = history.receive(packet, 1)
    assert (cursor, dropped) == (4, 1)
    assert polls == [[3, 2, 0., None], [4, 3, 0., .5]]
    assert history.receive(packet, cursor) == (cursor, 0, [])
    with pytest.raises(ValueError, match="gap"):
        history.receive(json.dumps({**json.loads(packet), "missing": 0}), 1)


def test_heading_precedes_this_ticks_gyro_and_does_not_extrapolate_a_missing_sample():
    ticks = [[k / 25 + .01, None, None, [0.] * 5 + [91. if k < 5 else -89.], None, None] for k in range(6)]
    ticks[1][3] = None
    a, b = history.samples(dict(log=ticks, gyro_bias=[0., 0., 1.]), 2)
    assert a["yaw"] == 0.
    assert b["yaw"] == pytest.approx(math.radians(4 * 90 / (25 * .9909)))


def test_lost_request_does_not_consume_an_intermediate_reading():
    polls = [dict(lo=i, hi=i + .1, raw=v, yaw=0.) for i, v in enumerate((.9, .4, .9, .9))]
    replies = [dict(decision=i + 1, request=i + .2, ticks=[i * 5]) for i in range(3)]
    sources, = history.schedules(replies)
    first, last = history.packets(polls, replies, sources, 2, omit=2)
    assert [r[-1] for r in first["rows"]] == [.9]
    assert [r[-1] for r in last["rows"]] == [.4, .9]
    assert last["source"] == 3 and not last["missing"]


def test_first_receipt_cannot_use_a_fresher_short_reading_from_the_next_request():
    run = dict(complete=1, first=5, last=15)
    rows = [dict(tick=t, decision=d, min_ms=a - 10, max_ms=a) for t, d, a in ((5, 1, 420), (10, 1, 220), (15, 2, 5))]
    first, = history.arrivals_by_run([run], rows)
    assert (first["first_max_ms"], first["max_ms"], first["tick"], first["received"]) == (420, 220, 10, 3)


def test_forecast_uses_delivered_window_only_and_excludes_both_held_out_walks():
    rows = [dict(raw=x) for x in (.8, .3, .9, .9, .9, .6, .5)]
    batch = [dict(decision=1, source=5, missing=0, rows=[[p["raw"]] for p in rows[:5]])]
    obs, = history.windows(batch, rows)
    assert (obs["last"], obs["history"], obs["target"]) == (0, 2, 1)
    obs2 = dict(obs, target=0, history=0)
    forecasts = list(report.predict([dict(obs, walk="a1"), dict(obs, walk="b1"), dict(obs2, walk="a2")]))
    assert forecasts[0]["p_history"] == .5 and forecasts[0]["p_last"] == 1 / 3
    rows[6]["raw"] = None
    assert not list(history.windows(batch, rows))


def test_source_ambiguity_gives_bounds_not_extra_walks(monkeypatch):
    monkeypatch.setattr(report, "CAPACITIES", (5,))
    monkeypatch.setattr(report.command_clock, "SLACK_MS", (2,))
    scenarios = [dict(walk=w, slack_ms=2, capacity=5, schedule=i, omit=omit, lost=n, runs=1, recent=1,
                      snapshots=3, polls=15, delivered=15 - n)
                 for w, i, n in (("a1", 0, 1), ("b1", 0, 2), ("b1", 1, 3)) for omit in (None, 2)]
    regular, omitted = report.bounds(dict(arrivals=[], coverage=scenarios))
    for r in (regular, omitted):
        assert (r["walks"], r["runs_min"], r["runs_max"]) == (2, 2, 2)
        assert (r["lost_min"], r["lost_max"]) == (3, 4)
