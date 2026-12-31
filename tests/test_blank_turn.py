from types import SimpleNamespace

import numpy as np
import pytest

from robot import blank_turn as turn, search_trial
from spider import forage2d, mat_slam, world2d


def test_reveal_requires_a_new_line_from_the_lens_and_a_usable_range():
    candidates = np.array([[1., 0.], [.5, 0.], [2.2, 0.], [0., 1.], [-1., 0.]])
    posts = np.array([[.30, 0.], [-1.2, 0.], [0., .02]])
    np.testing.assert_array_equal(turn.visible(candidates, posts, 0.), [False, False, False, True, True])
    np.testing.assert_array_equal(turn.visible(candidates, posts, .05), [False, False, False, True, True])
    np.testing.assert_array_equal(turn.visible(candidates, posts, .10), [True, False, False, True, True])


def test_two_real_returns_are_needed_and_near_reports_veto_even_across_the_wrap():
    samples = np.zeros((6, 4))
    samples[:, 2] = np.radians([90., 90., 65., -90., -90., 360.])
    samples[:, 3] = 1.
    walls = np.full((1, 7), forage2d.WALL_REACH)
    camera = np.zeros((1, 2)), np.array([np.pi / 2]), walls

    def choices():
        return set(turn.allowed(samples, camera, np.zeros(3))[0])

    assert choices() == {-1, 1}
    samples[3, 3] = world2d.SONAR_MAX
    assert choices() == {1}
    samples[2, 3] = .38
    assert not choices()
    samples[2, 3] = 1.
    walls[0, 3] = forage2d.WALL_NEAR[3]
    assert not choices()


def test_worst_view_then_total_then_clearance_then_left():
    gaps = {-1: .9, 1: .7}
    assert turn.choose(gaps, {-1: [6, 6, 1, 6], 1: [2] * 4}) == 1
    assert turn.choose(gaps, {-1: [2] * 4, 1: [2, 2, 2, 3]}) == 1
    assert turn.choose(gaps, {-1: [2] * 4, 1: [2] * 4}) == -1
    assert turn.choose({-1: .7, 1: .7}, {-1: [2] * 4, 1: [2] * 4}) == 1


def search(mode, sight=None):
    rule = turn.Scan((.188, .16, .088), mode)
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=mat_slam.MatSlam(1, 1))
    teacher = SimpleNamespace(memory=memory)
    actions = [np.zeros(3)]
    rule.polls.append((0., 0., 0., 1.))
    for i, yaw in enumerate(np.radians([0., 0., 0., 90., 180., 270., 359., 360., 360., 365., 730.])):
        rule.polls.extend([(0., 0., yaw, 1.)] * turn.return_scan.RATE)
        o = dict(alive=np.ones(1, bool), pos=memory.pos, heading=np.array([yaw]), walls=np.ones((1, 7)),
                 sonar_fresh=[True], reading=[1.], seen=[sight == i])
        command, _ = rule.decide(o, teacher, actions[-1][None], np.array([[.1, .3, 0., 0.]]))
        actions.append(command[0])
    return rule, np.array(actions[1:])


def test_one_step_or_pause_after_a_blank_net_turn_releases_on_the_first_usable_report():
    for mode in turn.ARMS:
        rule, actions = search(mode)
        assert rule.tried == 7 and actions[6, 0] > 0. and actions[9, 0] > 0. and actions[10, 0] > 0.
        assert rule.side == 0 if mode == "pause" else abs(rule.side) == 1
        np.testing.assert_array_equal(actions[7:9], [[0., 0., .5 * rule.side]] * 2)
    rule, actions = search("reveal", sight=8)
    assert list(rule.lateral) == [7] and not actions[8].any() and actions[9, 0] > 0.
    rule, actions = search("space", sight=1)
    assert rule.tried is None and not actions[:, 1:].any()


def test_old_searches_still_forbid_translation_and_new_ones_must_match_authorised_ticks():
    track = dict(action=np.zeros((75, 4)), decision=np.zeros((2, 18)), touch=np.zeros(1500))
    track["decision"][:, 0] = 25, 50
    track["decision"][:, 11] = np.inf
    track["action"][25:50, 2] = .5
    with pytest.raises(ValueError, match="unplanned"):
        search_trial.events(track, 0)
    assert search_trial.events(track, 0, lateral={0: .5})["moved_before"]
    track["action"][50, 2] = .5
    with pytest.raises(ValueError, match="unplanned"):
        search_trial.events(track, 0, lateral={0: .5})


def test_replay_exposes_only_delivered_readings_through_the_first_net_revolution():
    from robot import blank_turn_audit

    d = np.zeros((5, 18))
    d[:, 0] = np.arange(1, 6) * 25
    d[:, 11:13] = np.inf
    d[4, 1] = 1
    trace = dict(action=np.zeros((125, 4)), views=np.ones((5, 10)), signal=np.zeros((26, 6)), decision=d)
    trace["signal"][5::5, 2] = np.radians([5., 200., 0., -356., -400.])
    tick, samples, walls, previous = blank_turn_audit.fork(trace)
    assert tick == 100 and samples.shape == (21, 4) and walls.shape == (4, 7)
    trace["signal"][:] = np.nan
    assert np.isfinite(samples).all() and previous.shape == (3,)
    trace["signal"][:] = 0.
    trace["signal"][10:, 2] = 7.
    d[0, 1] = 1
    assert blank_turn_audit.fork(trace) is None
