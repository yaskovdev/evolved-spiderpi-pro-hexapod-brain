import numpy as np
import pytest

from robot import acceleration_travel as travel, joint_travel


def test_project_history_on_current_step_with_board_y_forward_and_x_right():
    log = [[None, None, None, [x, y, 1.]] for x, y in ((.1, .2), (-.1, -.2))]
    a = travel.horizontal(log)
    np.testing.assert_allclose(a, [[.2, -.1], [-.2, .1]])
    f = travel.features(np.array([[.004, 0., 0.], [0., .008, .01]]), a)
    np.testing.assert_allclose(f["pace"][:, -2:], [[.004, 0.], [0., .012]])
    np.testing.assert_allclose(f["along"][:, -2:], [[0., 0.], [0., .004]])
    np.testing.assert_allclose(f["across"][:, -2:], [[0., 0.], [0., .008]])
    log[1][3] = None
    with pytest.raises(ValueError, match="missing"):
        travel.horizontal(log)


def test_impulse_expires_after_one_window_and_returns_in_the_delayed_control():
    base = np.tile([.004, 0., 0.], (53, 1))
    base[26] = 0.
    a = np.zeros((len(base), 2))
    a[1, 0] = .4
    f = travel.features(base, a)
    assert f["along"][1, -2] == pytest.approx(.004)
    assert f["along"][25, -2] > 0.
    assert not f["along"][26:, -2:].any()
    assert not f["late"][:27, -2:].any()
    np.testing.assert_allclose(f["late"][27:, -2:], f["along"][2:28, -2:])
    assert not f["across"][:, -2:].any()


def test_no_motion_from_stationary_readings_or_zero_translation_features():
    command = np.zeros((31, 3))
    demand = np.full((31, 18), 500)
    samples = (command, np.zeros(31), demand, joint_travel.targets(demand), np.zeros((31, 2)))
    _, terms = travel.design(*samples)
    weights = {k: np.ones(x.shape[2]) for k, x in terms.items()}
    paths = travel.predict(*samples, weights)
    for name in ("still", "fit", *travel.EXTRA):
        np.testing.assert_array_equal(paths[name], 0.)


def test_every_prefix_is_independent_of_future_commands_and_acceleration():
    rng = np.random.default_rng(439)
    demand = rng.integers(350, 650, (64, 18))
    x = (rng.uniform(-1., 1., (64, 3)), rng.normal(size=64), demand, joint_travel.targets(demand),
         rng.normal(size=(64, 2)))
    _, terms = travel.design(*x)
    weights = {name: rng.normal(size=v.shape[2]) for name, v in terms.items()}
    paths = travel.predict(*x, weights)
    for end in (1, 24, 25, 26, 52):
        prefix = travel.predict(*(v[:end] for v in x), weights)
        for name in travel.EXTRA:
            np.testing.assert_allclose(prefix[name], paths[name][:end + 1], rtol=0., atol=1e-13)


def test_neither_approach_from_the_held_out_start_enters_the_fit():
    walks = [f"{arm}{i}" for i in range(1, 7) for arm in "ab"]
    resets = [f"reset{i}" for i in range(14)]
    folds = list(travel.folds(walks, resets))
    for _, i, train, test in folds[:-1]:
        assert sorted(train + list(test)) == sorted(walks)
        assert all(int(w[1]) != i for w in train)
    assert sorted(w for _, _, _, test in folds[:-1] for w in test) == sorted(walks)
    assert folds[-1][2:] == (sorted(resets), sorted(walks))
