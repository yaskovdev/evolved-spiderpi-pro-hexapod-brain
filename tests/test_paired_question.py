import numpy as np
import pytest

from robot import paired_question as policy, paired_question_audit as audit, paired_question_fit as fit


def menus(n):
    return fit.Menus(np.arange(n), np.zeros((n, 2, len(policy.QUESTIONS))),
                     np.zeros((n, 2, len(policy.ROUTES), 3), dtype=np.int64))


def test_pair_can_prefer_twenty_complete_pairs_to_sixty_isolated_landings():
    m = menus(80)
    m.observed[:, 1, policy.QUESTIONS.index("range")] = 1.
    for rows, side, action in ((slice(20), 0, "spinhold"), (slice(20), 1, "hold-36"),
                               (slice(20, 50), 0, "straight"), (slice(50, 80), 1, "taper+12")):
        m.outcomes[rows, side, policy.ROUTES.index(action), 0] = 1
    for x in (m.observed, m.outcomes):
        x[1::2] = x[1::2, ::-1].copy()
    rules = fit.fit({"turn": m})
    assert rules["pair"] == policy.Rule("turn", "range", 0., "spinhold", "hold-36")
    assert rules["point"] == rules["same"] == policy.Rule("turn", "range", 0., "straight", "taper+12")
    assert rules["clock"] == rules["flat"] == policy.Rule("turn", "", None, "straight", "")
    audit.verify({"turn": m}, rules)
    with pytest.raises(ValueError, match="independent enumeration"):
        audit.verify({"turn": m}, dict(rules, pair=rules["point"]))


def test_stops_and_repeated_rooms_cannot_supply_support_for_a_branch():
    m = menus(128)
    m.draws = np.repeat(np.arange(32), 4)
    m.observed[:32, :, 0] = 1.
    m.observed[32:64] = np.nan
    m.outcomes[32:64, :, :, 1:] = [1, 12]
    m.outcomes[:32, :, 1, 0] = 1
    m.outcomes[64:, :, 0, 0] = 1
    rules = fit.fit({"turn": m})
    assert not rules["pair"].question
    m.draws = np.arange(128)
    assert fit.fit({"turn": m})["pair"] == policy.Rule("turn", "blank", 0., "spinhold", "gain")
    scores = m.scores(m.observed[:, :, 0] <= 0.)
    assert tuple(scores[0, 1]) == (96, -64, 192, -768)


def test_identical_departure_inputs_ignore_other_proposals_and_distinguish_a_missing_range():
    from robot import rank_routes

    inputs = np.zeros((len(rank_routes.MENU), rank_routes.PLAN + 38))
    inputs[:, rank_routes.PLAN] = 1.5
    rule = policy.Rule("retry", "echo_seen_0", 0., "straight", "hold+36")
    assert rule.decide(policy.features(inputs, True, False)) == (True, "straight")
    inputs[1:] = 1.
    inputs[:, -9:] = .2
    assert rule.decide(policy.features(inputs, True, False)) == (True, "straight")
    inputs[:, rank_routes.PLAN + 7] = 1.
    assert rule.decide(policy.features(inputs, True, False)) == (False, "hold+36")


def test_online_question_preserves_the_original_proposal_before_choosing_an_offset():
    from robot import cause_report, rank_routes, return_scan
    from spider import forage2d, world2d

    reports = np.zeros((return_scan.BLOCK, 4))
    reports[:, 3] = world2d.SONAR_MAX
    reports[-1, 3] = .47
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    goal = np.array([1., 0.])
    expected, _ = cause_report.replay(reports, walls, goal, rank_routes.Scan(None, elapsed=len(walls)))
    scan = policy.Scan(None, policy.Rule("retry", "magnitude", 0., "spinhold", "hold+36"), None)
    scan.ranges.extend(walls)
    _, bend = cause_report.replay(reports, walls, goal, scan)
    np.testing.assert_array_equal(scan.inputs, expected.inputs)
    assert scan.original == expected.original != 0.
    assert not scan.answer and scan.choice == "hold+36" and bend == .36


def test_a_cancelled_request_uses_the_turn_history_without_claiming_a_step():
    from robot import paired_question_lock as lock, rank_routes

    turn = dict(spinhold=dict(bend="", clean=0, touch=1, contact_s=".004"))
    left = dict(spinhold=dict(bend=".1"))
    group = dict(menus=dict(turn=turn, left1=left), retry=dict(schedule="left1"), reveal=dict(schedule="turn"))
    assert lock.menu(group, "retry") is left
    assert lock.menu(group, "reveal") is turn
    x, y = lock.walk_data(lock.menu(group, "left0"), True, {})
    assert np.isnan(x).all() and set(y) == {(0, 1, 4)}
    rule = policy.Rule("left0", "stepped", 0., "straight", "hold+36")
    scan = policy.Scan(None, rule, None)
    scan.inputs = np.zeros((len(rank_routes.MENU), rank_routes.PLAN + 38))
    scan.checks = [(16, 6.5)]
    assert scan.select_step(None, None, None) is None
    scan.gaps = {1: .2}
    assert scan.select_step(None, None, None) is None
    assert scan.select(None) == "straight"


def test_full_replay_checks_the_last_command_even_when_a_fall_prevents_the_next_poll():
    from types import SimpleNamespace

    from robot import branch_audit, echo_clock, return_body, return_walk
    from spider import forage2d, mat_slam, world2d

    class Teacher:
        def __init__(self, n):
            self.previous, self.command = np.zeros((n, 3)), np.zeros((n, 4))
            self.memory = SimpleNamespace(pos=np.zeros((n, 2)), heading=np.zeros(n), now=0.,
                                          mat_slam=mat_slam.MatSlam(n, 1))

        def __call__(self, observation):
            return self.command

    ticks = return_body.HZ + echo_clock.EVERY
    reports = np.zeros((ticks // echo_clock.EVERY, 4))
    reports[:, 3] = world2d.SONAR_MAX
    views = np.array([[return_body.HZ, 0, 0, 0, *([forage2d.WALL_REACH] * 7), np.inf, np.inf]])
    commands = np.zeros((ticks, 3))

    def replay(fell):
        scan = policy.Scan(return_walk.SPEEDS, policy.Rule("turn", "", None, "spinhold", ""), None)
        return branch_audit.replay_scan(Teacher, (reports, views, commands), scan, fell=fell)

    assert replay(True).choice is None
    with pytest.raises(ValueError, match="polling clock"):
        replay(False)
    commands[-1, 2] = .5
    with pytest.raises(AssertionError):
        replay(True)


def test_replay_table_cannot_invent_a_step_or_choose_different_answers_for_identical_histories():
    from robot import paired_question_report as report

    checks = [dict(delay=0, tick=400, left=None, right=None, reveal=None),
              dict(delay=1, tick=425, left=.2, right=None, reveal=1)]
    rule = policy.Rule("retry", "range", .8, "spinhold", "hold+36")
    row = dict(schedule="left1", tick="425", side="1", override="25", inputs="same", leave="875",
               bend=".36", answer="0", path="hold+36", request="hold+36")
    answers = {}
    report.check_decision(row, rule, checks, answers)
    with pytest.raises(ValueError, match="search or veto"):
        report.check_decision(row, rule, checks[:1], answers)
    with pytest.raises(ValueError, match="identical histories"):
        report.check_decision(dict(row, answer="1", request="spinhold", path="spinhold"), rule, checks, answers)
    with pytest.raises(ValueError, match="branch or route"):
        report.check_decision(dict(row, path="straight"), rule, checks, answers)


def test_film_explains_the_observation_not_the_truth_of_the_lower_branch():
    from robot.paired_question_film import question

    rule = policy.Rule("retry", "stepped", 0., "spinhold", "taper-48")
    for stepped in (False, True):
        x = np.zeros(len(policy.QUESTIONS))
        x[policy.QUESTIONS.index("stepped")] = stepped
        answer, _ = rule.decide(x)
        expected = "Stepped before departure" if stepped else "No step before departure"
        assert question(rule, str(int(answer))) == expected
    bearing = policy.Rule("retry", "bearing", np.pi / 6, "gain", "spinhold")
    assert question(bearing, "0") == "Bearing > 30.00 deg"
    assert not question(bearing, "")


def test_joint_report_resamples_whole_draws_and_does_not_count_a_timeout_as_a_split():
    from robot import paired_question_report as report, view_route_trial
    from robot.width_pair_report import intervals

    cases = {}
    for room, (_, layout, seed) in view_route_trial.starts([1, 2]):
        left = layout.startswith("left")
        good = seed == 1 or left
        row = dict(seed=seed, hit=int(good), clean=int(good), any_load=int(good), touch=0,
                   inputs=layout if good else "", path="straight" if good else "",
                   answer=str(int(left)) if good else "")
        cases[room, layout, seed] = dict(pair=row, region=dict(row, clean=0))
    _, paired, details = report.groups(cases, [1, 2], ["region", "pair"])
    assert sum(d["split"] for d in details if d["arm"] == "pair") == 4
    data = {("all", "all"): paired["all", "all"]}
    result, = intervals(data, seed=430, contrasts=[("pair", "region")], metrics=["two_clean"])
    assert result["draws"] == 2 and result["n"] == 8 and result["net"] == 4
    assert (result["low"], result["high"]) == (0, 8)
