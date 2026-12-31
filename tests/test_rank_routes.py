import numpy as np
import pytest
import torch

from robot import early_trial, rank_choices, rank_fit, rank_report, rank_routes as routes, rank_trial as trial
from robot import family_fit, masked_fit, return_body, return_scan, sided_fit, width_pair
from spider import forage2d, world2d


def test_holdout_changes_only_the_sounder_between_repeats_and_never_enters_training():
    train = {seed for _, _, seed in trial.keys("train")}
    test = list(trial.keys("test"))
    assert train.isdisjoint(seed for _, _, seed in [*test, *early_trial.keys(), *trial.keys("pilot")])
    for shape in ("chair", "gate"):
        key = next(k for k in test if k[1].endswith(shape))
        _, layout, seed = key
        with pytest.raises(ValueError):
            trial.draw(seed, "ahead-scatter")
        with pytest.raises(ValueError):
            trial.draw(trial.TRAIN, layout)
        rooms = [trial.scene(k) for k in test if k[2] == seed]
        assert {r.condition for r in rooms} == set(trial.omit_trial.MODES)
        for name in ("half", "initial_disc", "initial", "centres", "missed_posts", "ghost", "hidden"):
            for r in rooms[1:]:
                np.testing.assert_array_equal(getattr(r, name), getattr(rooms[0], name))


def history():
    seconds = 8
    views = np.zeros((seconds, 13))
    views[:, 0] = return_body.HZ * np.arange(1, seconds + 1)
    views[:, 4:11] = forage2d.WALL_REACH
    views[:, 11] = 1.
    reports = np.zeros((seconds * return_scan.RATE + 1, 4))
    reports[:, 3] = world2d.SONAR_MAX
    return reports, views, np.zeros((seconds * return_body.HZ, 3))


def test_missing_ranges_differ_from_long_ranges_even_if_no_path_is_close():
    reports, views, commands = h = history()
    blank = routes.replay(h).inputs
    reports[-1, 3] = world2d.SONAR_MAX - .1
    long = routes.replay(h).inputs
    np.testing.assert_array_equal(blank[:, :routes.PLAN], long[:, :routes.PLAN])
    np.testing.assert_array_equal(blank[:, -9:], long[:, -9:])
    assert not np.array_equal(blank, long)
    with pytest.raises(ValueError):
        routes.replay((np.column_stack([reports, reports[:, 3]]), views, commands))


def test_each_segment_has_its_own_left_and_right_and_a_finite_end():
    lines = np.array([[[0., 0.], [1., 0.], [1., 1.]]])
    sites = np.array([[1.3, .4], [.75, -.1]])
    gaps = width_pair.segment_gaps(sites, lines, sides=True)
    np.testing.assert_allclose(gaps[0, :, :, 0], [[.5, .1], [np.hypot(.25, .1), .3]])
    reflected = width_pair.segment_gaps(sites * [1, -1], lines * [1, -1], sides=True)
    np.testing.assert_array_equal(reflected, gaps[..., ::-1, :])
    np.testing.assert_array_equal(sided_fit.folded(reflected), sided_fit.folded(gaps))


def test_empty_half_plane_is_not_a_distant_return_and_on_line_constrains_both():
    lines = np.array([[[0., 0.], [1., 0.]]])
    gaps = width_pair.segment_gaps(np.array([[.5, -2.]]), lines, sides=True)
    np.testing.assert_array_equal(gaps[0, 0], [[.6, 0], [.6, 1]])
    np.testing.assert_array_equal(sided_fit.folded(gaps)[0, 0], [[.6, 1], [.6, 0]])
    on_line = width_pair.segment_gaps(np.array([[.4, 0.]]), lines, sides=True)
    np.testing.assert_array_equal(on_line[0, 0], [[0, 1], [0, 1]])


def test_delivered_scan_keeps_the_original_inputs_and_cannot_change_the_reference_proposal():
    h = history()
    for echo in (world2d.SONAR_MAX, .47):
        h[0][-1, 3] = echo
        old = routes.replay(h)
        scan = routes.replay(h, sides=True)
        assert (old.goal, old.original) == (scan.goal, scan.original)
        np.testing.assert_array_equal(sided_fit.design(scan.inputs, "swap"), old.inputs)
        for method in ("sidedpair", "foldpair"):
            x = sided_fit.design(scan.inputs, method)
            np.testing.assert_array_equal(x[:, :old.inputs.shape[1]], old.inputs)
            np.testing.assert_array_equal(x[:, old.inputs.shape[1]::2].reshape(len(x), -1, 2).min(axis=-1),
                                          old.inputs[:, -9:])


def test_masked_copy_ignores_camera_ranges_but_preserves_the_proposal_echoes_and_labels():
    reports, views, _ = history()
    samples = reports[-return_scan.BLOCK:]
    sectors = views[-len(return_scan.LOOKS):, 4:11]

    def menu(bend=.12):
        return routes.features(8, (0., 1.), (0., 1.), 0, bend, np.array([[.5, .1]]), samples, sectors)

    clear = menu()
    sectors[:] = np.linspace(.3, .6, 7)
    near = menu()
    assert not np.array_equal(clear, near)
    x = family_fit.mark_default(np.stack((clear, near)))
    y = np.arange(2 * len(routes.MENU) * 4).reshape(2, -1, 4)
    mean = x.mean(axis=(0, 1))
    hidden, _ = masked_fit.copies(x, y, mean, shared=False)
    np.testing.assert_array_equal(hidden[0], hidden[1])
    assert not np.array_equal(hidden, x)
    both, labels = masked_fit.copies(x, y, mean, shared=True)
    np.testing.assert_array_equal(both, np.concatenate((x, hidden), axis=1))
    np.testing.assert_array_equal(labels, np.tile(y, (1, 2, 1)))
    assert not np.array_equal(masked_fit.masked(menu(.24), mean), hidden[0, :, :-1])
    samples[-1, 3] = .47
    assert not np.array_equal(masked_fit.masked(menu(), mean), hidden[0, :, :-1])


def test_smaller_gain_compares_with_the_default_on_each_view_before_combining():
    visible = np.full((len(routes.MENU), 4), .2)
    hidden = np.full_like(visible, .7)
    visible[1], hidden[1] = .9, .6
    visible[2], hidden[2] = .3, .8
    assert routes.select(masked_fit.combine(visible, hidden, agree=False)) == routes.MENU[1]
    assert routes.select(masked_fit.combine(visible, hidden, agree=True)) == routes.MENU[2]
    hidden[2, -1] = .69
    assert routes.select(masked_fit.combine(visible, hidden, agree=True)) == "spinhold"


def test_early_selection_preserves_the_goal_and_rejects_a_gain_at_the_expense_of_load():
    h = history()
    h[0][-1, 3] = .47
    scores = np.zeros((len(routes.MENU), 4))
    base = routes.replay(h, lambda _: scores)
    assert base.choice == "spinhold"
    scores[routes.MENU.index("wide-72")] = [1., 1., 3., -.2]
    scores[routes.MENU.index("taper-48")] = [0., 1., 2., 1.]
    for arm in ("hold+24", "wide+60"):
        scores[routes.MENU.index(arm)] = [1., 0., 1., 0.]
    changed = routes.replay(h, lambda _: scores)
    assert changed.choice == "hold+24" and changed.second_fraction == 1.
    assert base.original == changed.original and base.goal == changed.goal
    np.testing.assert_array_equal(base.inputs, changed.inputs)


def test_comparisons_ignore_ties_and_balance_starts_not_the_number_of_winning_paths():
    y = torch.tensor([[[1.], [0.], [0.], [0.]], [[1.], [1.], [0.], [0.]]])
    scores = torch.zeros_like(y, requires_grad=True)
    loss = rank_fit.paired_loss(scores, y)
    loss.backward()
    assert scores.grad[0, 0] < 0 and (scores.grad[0, 1:] > 0).all()
    torch.testing.assert_close(scores.grad[0, 0], scores.grad[1, :2].sum(dim=0))
    assert rank_fit.paired_loss(scores, torch.ones_like(y)) == 0
    assert rank_fit.paired_loss(y, y) < loss < rank_fit.paired_loss(-y, y)
    torch.testing.assert_close(rank_fit.paired_loss(y + 2, y), rank_fit.paired_loss(y, y))


def test_fitting_rejects_test_starts_old_challenge_pilots_and_duplicate_draws():
    for other in (trial.TEST, trial.PILOT, next(early_trial.keys())[-1], trial.TRAIN):
        with pytest.raises(ValueError):
            rank_fit.check_seeds([trial.TRAIN, other])


def test_the_same_history_gives_the_same_choice_without_access_to_the_room_or_outcomes():
    h = history()
    keys = list(trial.keys("test"))
    scans = dict.fromkeys([keys[0], keys[15]], h)

    def scores(x):
        return np.repeat(x[:, 6:7], 4, axis=1)

    rows, x, _ = rank_choices.choose(scans, dict.fromkeys(rank_fit.METHODS, scores))
    np.testing.assert_array_equal(x[0], x[1])
    assert [r["rank"] for r in rows] == ["wide+84"] * 2
    no_route = {"spinhold": dict(bend="")}
    with pytest.raises(ValueError):
        rank_report.assign({keys[0]: no_route}, {keys[0]: rows[0]})
    rank_report.assign({keys[0]: no_route}, {})
    assert all(no_route[m] is no_route["spinhold"] for m in rank_fit.METHODS)


def test_rate_shuffles_departures_across_headings_not_shapes_or_modes_and_refits_each_draw():
    def entry(seed, layout, choice, old, new, mode="both", departed=True):
        def motion(arm, value):
            return dict(arm=arm, seed=seed, condition=mode, layout=layout, bend="0" if departed else "",
                        **dict.fromkeys(rank_report.METRICS, value))
        g = dict(spinhold=motion("spinhold", old), straight=motion("straight", new))
        g["rank"] = g[choice]
        return (mode, layout, seed), g

    groups = dict([entry(1, "ahead-chair", "straight", 0, 1),
                   entry(2, "away-chair", "spinhold", 1, 0),
                   entry(3, "ahead-chair", "spinhold", 1, 0, departed=False),
                   entry(4, "away-gate", "straight", 0, 1),
                   entry(1, "ahead-chair", "spinhold", 1, 0, mode="mixed")])
    batch = rank_report.collect(groups, False)["both+mixed", "all"]
    np.testing.assert_equal(rank_report.totals(batch, "rate")[:, 0], [.5, .5, 1., 1., 1.])
    w = np.array([[1, 1, 1, 1, 1], [2, 1, 0, 0, 2], [0, 0, 5, 0, 0]])
    np.testing.assert_allclose(rank_report.shuffled(batch, w)[:, 0], [4., 5 / 3 + 2, 5.])
    rows = rank_report.intervals({("both+mixed", "all"): batch}, ["spinhold"])
    assert next(rows)["draws"] == 4
