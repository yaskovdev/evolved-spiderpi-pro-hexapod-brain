import numpy as np
import pytest

from robot import body_query, command_preview as preview, early_routes, rank_routes, return_body, return_scan, return_walk
from spider import forage2d, sonar_route, world2d


def history(seconds=8):
    views = np.zeros((seconds, 13))
    views[:, 0] = return_body.HZ * np.arange(1, seconds + 1)
    views[:, 4:11] = forage2d.WALL_REACH
    views[:, 11:13] = 1., .19
    reports = np.zeros((seconds * return_scan.RATE + 1, 4))
    reports[:, 2] = 1.2
    reports[:, 3] = world2d.SONAR_MAX
    reports[-1, 3] = .47
    return reports, views, np.zeros((seconds * return_body.HZ, 3))


def test_history_ends_before_first_route_command_and_uses_departure_axes():
    reports, views, orders = h = history()
    reports[-1, :3] = .2, 0., np.pi / 2
    orders[-return_body.HZ:, 1] = .25
    state, past = preview.recent(h)
    state = state.reshape(-1, 4)
    np.testing.assert_array_equal(state[:, -1], [0] * 4 + [1] * 8)
    np.testing.assert_allclose(state[-1, :3], [0., -.2, np.pi / 2 - 1.2], atol=1e-14)
    np.testing.assert_array_equal(past[-3:], [0., .25, 0.])
    with pytest.raises(ValueError, match="departure"):
        preview.recent((reports, views, np.vstack((orders, [0., .5, -.5]))))
    reports, views, orders = h = history(16)
    orders[:4 * return_body.HZ] = -1.
    assert not preview.recent(h)[1].any()


def test_proposal_is_unbraked_and_only_past_and_remember_see_the_orders_sent():
    reports, views, orders = h = history()
    scan = rank_routes.replay(h)
    heading = reports[-1, 2]
    goal = scan.destination(0, views[-1, 11:13], heading)
    before, _ = preview.features(h)
    for x, (first, second) in zip(before, early_routes.PATHS.values(), strict=True):
        expected, _ = sonar_route.follow(goal, scan.axis[0] - heading, scan.distance[0], first, 0 if first else 2,
                                         return_walk.SPEEDS, second_fraction=second / first if first else 0.)
        np.testing.assert_allclose(x[-2 * preview.BLOCK:][:3], expected, atol=1e-14, rtol=0.)
    orders[-return_body.HZ:, 2] = .5
    after, _ = preview.features(h)
    for method in preview.METHODS:
        changed = not np.array_equal(preview.design(before, method), preview.design(after, method))
        assert changed == (method in ("past", "remember"))


def test_nominal_stop_pads_requests_not_the_last_pose_and_ablation_keeps_width():
    commands, poses = preview.preview([.1, 0.], 0., 0.)
    assert commands[1] > 0. and not commands[-3:].any()
    assert poses[-3] > .05
    np.testing.assert_array_equal(poses[-3:], poses[-6:-3])
    inputs = np.r_[1., np.zeros(preview.BLOCK), commands, poses]
    x = preview.design(inputs, "proposed")
    y = preview.design(inputs, "travel")
    np.testing.assert_array_equal(x + y - preview.design(inputs, "static"), inputs)
    assert x[1:-preview.BLOCK].any() and not x[-preview.BLOCK:].any()
    assert not y[1:-preview.BLOCK].any() and y[-preview.BLOCK:].any()


def test_best_clean_probability_then_length_then_menu_order():
    _, lengths = body_query.queries(1.)
    scores = np.zeros((len(preview.METHODS), len(lengths), len(rank_routes.TARGETS)))
    scores[:, 0, :] = .9
    scores[:, 1:4, 2] = .91
    scores[0, -1, 2] = .92
    chosen = preview.choose(scores, lengths)
    assert chosen["static"] == body_query.ROUTES[-1]
    assert set(chosen.values()) == {body_query.ROUTES[-1], body_query.ROUTES[1]}
    scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        preview.choose(scores, lengths)


def test_brier_counts_every_route_and_rejects_a_different_search_prefix():
    from robot import command_preview_report as report

    key = "centre", "left-native", 4290000
    rows = {key: dict(schedule="turn", inputs="stamp")}
    y = np.zeros((len(body_query.ROUTES), 4))
    y[-1] = [1., 1., 1., 1.]
    p = np.zeros((len(preview.METHODS), *y.shape))
    p[:, -1] = [1., .5, .25, 1.]
    scores = {key: (p, None)}
    menus = report.errors(rows, scores, {key: ("turn", "stamp", y)})
    row, = menus["all", "centre"]
    assert row["clean_preview"] == .75**2 / len(y)
    assert row["contact_static"] == 0.
    with pytest.raises(ValueError, match="search history"):
        report.errors(rows, scores, {key: ("turn", "different", y)})


def test_neither_clean_is_not_the_complement_of_two_clean():
    from robot import flank_hypotheses_report as report

    hit = dict(seed=0, hit="1", clean="1", touch="0", any_load=1)
    miss = dict(hit, clean="0", touch="1")
    assert report.together(hit, miss)["neither_clean"] == 0
    assert report.together(miss, miss)["neither_clean"] == 1


def test_the_last_translation_can_have_left_the_window_even_after_a_search_step():
    from robot import command_preview_report as report

    commands = np.zeros((12 * return_body.HZ + 1, 3))
    commands[:, 0] = .5
    assert report.last_move(commands) == ("turn", None)
    commands[0, 2] = -.5
    assert report.last_move(commands) == ("earlier", 12.)
    assert report.last_move(commands[:-1]) == ("recent", 12. - 1. / return_body.HZ)
