from types import SimpleNamespace

import numpy as np
import pytest

from robot import recheck_prefix, recheck_search, return_body, return_scan
from spider import forage2d, mat_slam, world2d


def spin(search, tail, *, beam=120, sight=None, near=None, rest=None, controller=recheck_search.Scan):
    rule = controller((.188, .16, .088), search)
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=mat_slam.MatSlam(1, 1))
    teacher = SimpleNamespace(memory=memory)
    rule.polls.append((0., 0., 0., world2d.SONAR_MAX))
    actions = [np.zeros(3)]
    views = []
    for i, angle in enumerate([0, 0, 0, beam, 180, 240, 359, 360, *tail]):
        yaw = np.radians(angle)
        echo = 1. if i == 3 else world2d.SONAR_MAX
        rule.polls.extend([(0., 0., yaw, echo)] * return_scan.RATE)
        if i == near:
            rule.polls[-2] = (0., 0., np.radians(120.), .08)
        walls = np.full((1, 7), forage2d.WALL_REACH)
        o = dict(alive=np.ones(1, bool), pos=memory.pos, heading=np.array([yaw]), walls=walls,
                 sonar_fresh=[True], reading=[echo], seen=[sight == i])
        views.append(((i + 1) * return_body.HZ, sight == i, 0., 0., *walls[0], np.inf, np.inf))
        command, _ = rule.decide(o, teacher, actions[-1][None], np.array([[.1, .3, 0., float(rest == i)]]))
        if rest == i:
            break
        actions.append(command[0])
    commands = np.repeat(actions, return_body.HZ, axis=0)[:len(views) * return_body.HZ + (rest is None)]
    return rule, np.array(actions[1:]), (np.array(rule.polls), np.array(views), commands)


def test_first_new_heading_uses_old_ranges_and_the_pause_forks_on_the_same_tick():
    searches = {s: spin(s, [390, 390, 390, 750]) for s in recheck_search.SEARCHES}
    reveal, original, history = searches["reveal"]
    assert reveal.side is None and len(reveal.checks) == 1
    decision = recheck_prefix.decide(history)
    assert decision["first_tick"] == 200 and decision["retry_tick"] == 225
    assert decision["side"] == decision["old_side"] == 1
    for name, side in (("retry", 1), ("hold", 0)):
        rule, actions, _ = searches[name]
        assert rule.side == side and [i for i, _ in rule.checks] == [7, 8]
        np.testing.assert_array_equal(actions[:8], original[:8])
        np.testing.assert_array_equal(actions[8:10], [[0., 0., .5 * side]] * 2)
        np.testing.assert_array_equal(actions[10:], original[10:])
    for name in recheck_search.SEARCHES:
        rule, _, _ = spin(name, [390, 390, 750], beam=90)
        assert list(rule.lateral) == [7, 8] and len(rule.checks) == 1


def test_sighting_rest_and_close_returns_cancel_the_step_or_its_second_command():
    for options in (dict(sight=8), dict(rest=8), dict(near=8)):
        rule, _, history = spin("retry", [390, 390, 390], **options)
        assert not rule.lateral and recheck_prefix.decide(history)["retry_tick"] is None
    for options in (dict(sight=9), dict(near=9)):
        rule, _, _ = spin("retry", [390, 390, 390], **options)
        assert list(rule.lateral) == [8]


def test_boundary_check_is_inclusive_but_no_retries_beyond_a_quarter_or_five_checks():
    for tail, beam, count, reason in (([390, 420, 450, 480], 210, 3, "quarter"),
                                      ([360] * 5 + [390], 120, 5, "five")):
        rule, _, history = spin("retry", tail, beam=beam)
        assert len(rule.checks) == count + 1 and not rule.lateral
        assert recheck_prefix.decide(history)["reason"] == reason
    for tail, beam in (([390, 420, 450], 180), ([360] * 4 + [390], 120)):
        rule, _, history = spin("retry", tail, beam=beam)
        assert rule.side == 1 and recheck_prefix.decide(history)["checks"] == len(tail)


def test_missing_poll_or_duplicate_decision_cannot_authorise_a_retry():
    _, _, (reports, views, actions) = spin("retry", [390, 390])
    with pytest.raises(ValueError, match="unpaired"):
        recheck_prefix.decide((reports[:-1], views, actions))
    views[8, 0] = views[7, 0]
    with pytest.raises(ValueError, match="delivery"):
        recheck_prefix.decide((reports, views, actions))


def test_only_ranges_received_by_the_retry_can_open_the_step():
    _, _, history = spin("reveal", [390, 390, 390], beam=180)
    reports, _, _ = history
    assert recheck_prefix.decide(history)["retry_tick"] is None
    reports[46:48, 2:] = [np.radians(300), 1.]
    row = recheck_prefix.decide(history)
    assert row["retry_tick"] == 250 and row["side"] == -1 and not row["old_side"]
    reports[41:43, 2:] = [np.radians(300), .38]
    assert recheck_prefix.decide(history)["retry_tick"] is None


def test_unchanged_starts_keep_the_matching_route_and_new_departures_are_not_clean_by_default():
    from robot import recheck_search_report as report

    unchanged = dict(check=dict(veto=1, retry_tick=None), reveal=dict(departed=0, hit=0),
                     **{"reveal-gain": dict(departed=0, hit=0)})
    report.pair(unchanged, unchanged["check"], {})
    assert unchanged["retry"] is unchanged["reveal"] and unchanged["hold-gain"] is unchanged["reveal-gain"]
    changed = dict(check=dict(veto=1, retry_tick=450), reveal=dict(departed=0),
                   retry=dict(departed=1, override=50, during=0, touch=1, hit=1, clean=0, any_load=1))
    result = report.recovery([unchanged, changed], "retry")
    assert result["no_route"] == 2 and result["recovered"] == result["recovered_hit"] == 1
    assert result["during"] == result["recovered_clean"] == 0 and result["recovered_touch"] == 1


def test_scheduled_step_skips_an_earlier_opening_and_never_substitutes_the_other_side():
    from robot import search_menu, search_menu_prefix

    def schedule(name, **options):
        return spin(name, [370, 390, 425, 451, 455], beam=90, controller=search_menu.Scan, **options)

    rule, original, history = schedule("turn")
    offers = list(search_menu_prefix.opportunities(search_menu_prefix.prefix(history, len(original) * return_body.HZ)))
    search_menu_prefix.compare(rule, offers)
    assert [r["delay"] for r in offers if r["left"] is not None] == [0, 1]
    assert search_menu.available(offers) == dict(turn=None, left0=200, pause0=200, left1=225, pause1=225)
    for name in ("left2", "right0", "pause2", "right1"):
        rule, actions, _ = schedule(name)
        assert not rule.lateral
        np.testing.assert_array_equal(actions, original)
    for name, side in (("left1", 1), ("pause1", 0)):
        rule, actions, _ = schedule(name)
        assert rule.side == side
        np.testing.assert_array_equal(actions[:8], original[:8])
        np.testing.assert_array_equal(actions[8:10], [[0., 0., .5 * side]] * 2)
        assert schedule(name, sight=8)[0].side is None
        assert schedule(name, near=8)[0].side is None


def test_unstepped_history_ends_at_the_sighting_or_last_check_not_an_earlier_opening():
    from robot import search_menu, search_menu_prefix as menu

    for sight, last in ((None, 11), (9, 10)):
        rule, _, history = spin("turn", [375, 420, 451, 460], beam=90, sight=sight, controller=search_menu.Scan)
        saved = menu.prefix(history, last * return_body.HZ)
        offers = list(menu.opportunities(saved))
        menu.compare(rule, offers)
        menu.check_window(saved, offers)
        shortened = menu.prefix(saved, (last - 1) * return_body.HZ)
        with pytest.raises(ValueError, match="unfinished"):
            menu.check_window(shortened, list(menu.opportunities(shortened)))
        with pytest.raises(ValueError, match="extra"):
            menu.check_window(menu.prefix(history, (last + 1) * return_body.HZ), offers)
