import numpy as np

from robot import view_route_trial as trial


def test_check_sees_the_current_reading_but_not_the_next_action_or_hidden_echo():
    from robot import echo_clock, return_body

    tick = return_body.HZ
    poll = tick // echo_clock.EVERY
    track = dict(signal=np.zeros((poll + 2, 6)), action=np.zeros((tick + 1, 4)), decision=np.zeros((2, 18)))
    track["decision"][:, 11:13] = np.nan

    def stamp():
        return trial.fingerprint(trial.delivered(track, tick))

    original = stamp()
    track["signal"][poll, 4:] = .2, 1.
    track["signal"][poll + 1, 3] = .5
    track["action"][tick, 2] = -.5
    track["decision"][0, -1] = 1.
    track["decision"][1, 1] = 1.
    assert stamp() == original
    track["signal"][poll, 3] = .2
    assert stamp() != original
    track["signal"][poll, 3] = -0.
    assert stamp() == original
    track["decision"][0, 4] = .35
    assert stamp() != original


def test_a_cancelled_step_keeps_the_requested_route_only_after_a_blank_turn():
    from robot import view_route

    base = dict(bend="0.24", gain="hold-36")
    missed = dict(bend="", gain="")
    menus = dict(turn={"spinhold": base, "hold-36": object(), "straight": object()}, right1={"spinhold": missed})
    assert view_route.execution(menus, False, "left0", "straight") is menus["turn"]["hold-36"]
    assert view_route.execution(menus, True, "left0", "straight") is menus["turn"]["straight"]
    assert view_route.execution(menus, True, "right1", "straight") is missed
    assert view_route.execution(menus, True, "right1", "gain") is missed


def test_include_the_hold_control_only_if_there_was_a_veto_before_the_opening():
    from robot import view_route

    checks = [dict(delay=0, tick=425, left=None, right=None, reveal=None),
              dict(delay=1, tick=450, left=.04, right=None, reveal=1),
              dict(delay=2, tick=475, left=.12, right=.03, reveal=1)]
    assert view_route.schedules(checks) == dict(turn=None, left1=450, pause1=450, left2=475, right2=475)
    checks[0].update(right=.14, reveal=-1)
    assert view_route.schedules(checks) == dict(turn=None, right0=425, left1=450, left2=475, right2=475)


def test_fixed_search_and_route_are_ranked_as_a_pair_not_as_two_independent_decisions():
    from robot import search_menu_fixed, view_route_fixed

    hit = dict(clean=1, touch=0, contact_s=0.)
    miss = dict(clean=0, touch=0, contact_s=0.)
    base = dict(miss, bend=".1", gain="spinhold")
    menus = dict(turn=dict(spinhold=base, straight=miss), left0=dict(spinhold=base, straight=hit))
    g = dict(offers=[{}], menus=menus, turn=base)
    actions = tuple((s, r) for s in ("turn", "left0") for r in ("gain", "straight"))
    case = view_route_fixed.alternatives(g, actions)
    assert search_menu_fixed.fit({1: [(case, case)], 2: None}, [1], actions) == ("left0", "straight")
