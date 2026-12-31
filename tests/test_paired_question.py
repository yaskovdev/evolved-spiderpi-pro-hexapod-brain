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
