import numpy as np

from robot import clear_stop_audit, clear_stop_report, clear_stop_trial as trial


def test_last_poll_precedes_force_and_must_still_be_able_to_cut_the_walk():
    assert trial.polls(100, 1000) == list(range(45, -1, -5))
    assert trial.polls(100, 1001) == list(range(50, -1, -5))
    assert trial.polls(100, 2160) == list(range(95, 44, -5))
    assert trial.polls(103, 2160)[0] == 100
    assert trial.polls(100, 0) == trial.polls(100, None) == []


def test_warning_needs_an_executable_forward_command_and_a_delivered_range():
    action = np.zeros((20, 4))
    action[5:, 1] = 1.
    signal = np.zeros((5, 6))
    signal[:, 3] = [.33, 4., .40, .31, .28]
    signal[:, 4] = .31
    trace = dict(action=action, signal=signal, touch=np.zeros(2400))
    assert trial.cuts(trace) == (None, [], 15, None)
    signal[3, 3] = .41
    assert trial.cuts(trace) == (None, [], None, None)
    signal[2, 3] = .39
    trace["touch"][100] = 1
    assert trial.cuts(trace) == (100, [0], 10, 15)


def test_one_clear_poll_between_two_bad_ones_is_not_a_continuous_safe_window():
    grid = [dict(cut=tick, back=i, touch=touch, loaded=load, lead_ms=20 + i * 200)
            for i, (tick, touch, load) in enumerate([(60, 1, 1.), (55, 0, .5), (50, 1, 1.), (45, 0, .49)])]
    result = clear_stop_report.opportunity(grid)
    assert result["reversal"] and not result["last"] and result["latest_ms"] == 220
    assert result["clear"] == 2 and result["held"] == 1 and result["held_decisions"] == 0


def test_a_late_warning_cannot_erase_force_in_the_prefix_or_count_a_forced_load_as_a_hit():
    from robot import return_body

    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    m = room.physics()
    ref = dict(q=np.zeros((6, m.nq)), touch=np.zeros(100, int), belly=np.zeros(100, bool))
    ref["touch"][90] = m.geom("claw").id + 1
    tail = dict(q=np.zeros((101, m.nq)), touch=np.zeros(2000, int), belly=np.ones(2000, bool),
                obstacle="x1", loaded=1.)
    score = clear_stop_audit.score(ref, tail, 5, m)
    assert score["touch"] and score["first_s"] == .18 and score["part"] == "claw"
    assert score["any_load"] and not score["any_clean"] and not score["hit"]


def test_lowering_from_a_copy_leaves_the_walking_model_and_servo_state_alone():
    from copy import deepcopy

    from robot import return_body

    room = return_body.Room(dict(dx=1., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    body = return_body.Body(room, seconds=1)
    for _ in range(5):
        body.walk(np.array([0., .75, 0.]))
    gains = body.m.actuator_gainprm.copy()
    fork = deepcopy(body)
    tail = trial.descent(fork, 5)
    np.testing.assert_array_equal(tail["q"][0], body.d.qpos)
    np.testing.assert_array_equal(body.m.actuator_gainprm, gains)
    assert not fork.m.actuator_gainprm[:, 0].any()
    body.settle()
    np.testing.assert_array_equal(body.frames[5:], tail["q"])
