import numpy as np

from robot import echo_clock, gap_replay


def log(n):
    return [[k / 25, None, None, [0.] * 6, None, [0., 1., 0.]] for k in range(n)]


def test_missing_echo_keeps_its_phase_and_history_does_not_change_the_actual_walk():
    data = log(31)
    data[0][4] = .29
    data[10][4] = 2.
    data[30][4] = 5.
    rows = list(gap_replay.replay(data, 0.))
    assert [r["arc"] for r in rows] == [1, 0, 0, 0, 0, 0, 0]
    assert [r["history"] for r in rows] == [1, 1, 1, 1, 1, 1, 0]
    assert rows[1]["phase"] == 1 and np.isnan(rows[1]["echo"])
    assert not rows[0]["near"] and rows[0]["wide"]
    assert all(r["forward"] == 1. for r in rows)


def test_history_moves_with_the_gyro_only_after_the_read_and_never_brakes_standing():
    data = log(6)
    for r in data[:5]:
        r[5] = [0., 0., 0.]
    data[0][4] = .27
    data[5][4] = 2.
    data[5][3][5] = 90. * echo_clock.HZ * echo_clock.SCALE
    start, end = gap_replay.replay(data, 0.)
    assert not any(start[rule] for rule in gap_replay.RULES)
    assert not end["arc"] and end["history"]
    data[4][3][5] = data[5][3][5]
    assert not list(gap_replay.replay(data, 0.))[-1]["history"]


def test_earliest_change_is_scored_per_phase_against_last_gap_not_first_overlap():
    data = log(26)
    data[5][0], data[5][4], data[25][4] = .25, .21, .19
    data[6][0] = .26
    results = list(gap_replay.firsts("box", "wall-fold-7", list(gap_replay.replay(data, 0.))))
    by_phase = {r["phase"]: r for r in results if r["rule"] == "arc"}
    assert by_phase["all"]["first"] == .25 and by_phase["all"]["early"] == 1
    assert by_phase[1]["early"] and not by_phase[1]["less"]
    assert not by_phase[0]["early"] and not by_phase[0]["first_second"]
    assert by_phase[2]["first"] is None and not by_phase[2]["more"]
