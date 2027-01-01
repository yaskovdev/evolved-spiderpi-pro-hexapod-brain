import math

import numpy as np
import pytest

from robot import path_maps as bank
from spider import forage2d, landing, world2d


def test_reflections_preserve_the_landmark_visibility_and_number_of_obstacles():
    xy, count, reflects, half = bank.maps(1.3)
    assert 0 < half < len(xy) and not half % 2
    np.testing.assert_array_equal(xy[1::2], xy[::2] * [1., -1.])
    np.testing.assert_array_equal(count[1::2], count[::2])
    np.testing.assert_array_equal(reflects[1::2], reflects[::2])
    assert set(count) == set(range(6))
    active = np.arange(5) < count[:, None]
    assert np.linalg.norm(xy[:, :5], axis=2)[active].min() >= world2d.RADIUS + bank.POST
    assert np.linalg.norm(xy[:, :5] - xy[:, -1:], axis=2)[active].min() >= landing.DISC + bank.POST


def test_smaller_bank_is_a_fresh_draw_at_lower_resolution_not_half_the_survivors(monkeypatch):
    full = bank.maps(1.3)
    half = full[-1]
    small = bank.qmc.Sobol(19, scramble=True, seed=442).random_base2(11)
    monkeypatch.setattr(bank, "samples", lambda: small)
    for large, fresh in zip(full[:3], bank.maps(1.3)[:3], strict=True):
        np.testing.assert_array_equal(large[:half], fresh)


def test_unconfirmed_search_remains_a_whole_walk_and_cannot_be_given_a_route():
    from robot.path_maps_report import join

    walk = dict(schedule="turn", departure="", inputs="", room="centre", layout="left-block", seed="1")
    case = dict(retry=walk, menus={"turn": {"spinhold": walk}})
    choice = dict(walk, many="")
    row = join(case, choice, None, ("many",), bank.ROUTES)
    assert case["many"] is walk and row["many"] is None and not row["pairs"]
    with pytest.raises(ValueError, match="unmatched refusal"):
        join(case, dict(choice, many="straight"), None, ("many",), bank.ROUTES)


def test_return_can_be_from_the_side_of_a_post_outside_the_centre_ray():
    half = math.radians(8)
    c, s = math.cos(half), math.sin(half)
    for sign in (-1, 1):
        gap = .015
        hit = bank.sector(c - gap * s, sign * (s + gap * c), .025, c, s)
        assert hit == pytest.approx(.98)
        assert bank.sector(c - .026 * s, sign * (s + .026 * c), .025, c, s) == np.inf
        assert bank.sector(c, sign * s, .025, c, s) == pytest.approx(.975)
    assert bank.sector(-.2, 0., bank.POST, c, s) == np.inf
    assert bank.compatibility(.63, .28, .63) == 1.
    assert 0. < bank.compatibility(4., .28, 0.) < bank.compatibility(4., np.inf, 0.)


def test_invisible_post_still_blocks_the_target_and_walking_but_the_mat_makes_no_echo():
    scene = np.array([[.7, 0.], [1.4, 0.]])
    reflects = np.array([False, True])
    ray = (0., 0., 1., 0., 1., 0.)
    assert bank.predict(scene, 1, reflects, *ray, .63) == 1.4 - landing.DISC
    assert bank.predict(scene, 1, reflects, *ray, 0.) == .7 - bank.POST
    assert bank.predict(scene, 0, reflects, *ray, 0.) == np.inf
    assert not bank.visible(scene, 1, *ray[:4])
    assert bank.visible(scene, 0, *ray[:4])
    line = np.array([[[0., 0.], [.35, 0.], [1.05, 0.], [1.4, 0.]]])
    _, clear = bank.evaluate(scene[None], np.array([1]), reflects[None], np.empty((0, 9)), np.empty((0, 6)), line)
    assert not clear[0, 0]


def test_repeated_observations_count_once_per_channel_not_once_for_the_entire_scan():
    samples = np.zeros((31, 4))
    walls = np.full((6, 7), forage2d.WALL_REACH)
    beams, reports = bank.rays(samples, walls, np.zeros(6), 0.)
    assert len(beams) == 60
    assert beams[:, -1].sum() == pytest.approx(8.)
    assert reports[:, -1].sum() == pytest.approx(1.)
    samples[-1, 2] = math.pi
    beams, reports = bank.rays(samples, walls, np.zeros(6), 0.)
    assert beams[:, -1].sum() == pytest.approx(9.)
    assert reports[-1, 2] == 1.


def test_whole_scene_mass_can_disagree_with_first_mode_and_shortest_path():
    evidence = np.column_stack((np.log([.4, .3, .3]), np.zeros((3, 2))))
    clear = np.zeros((3, len(bank.ROUTES)))
    clear[0, 0] = 1.
    clear[1:, 1:3] = 1.
    lengths = np.ones(clear.shape[1])
    lengths[0] = .9
    scores, choices, _ = bank.summarize(evidence, clear, np.ones_like(lengths), lengths)
    assert choices[:2] == ["taper+12", "straight"]
    assert choices[-1] == "straight"
    np.testing.assert_allclose(scores[0, :3], [.4, .6, .6])


def test_entire_bank_matches_endpoint_and_perpendicular_distances_on_a_shifted_approach():
    d, shift = 1.35, np.array([-.08, .08])
    scenes, counts, reflects, _ = bank.maps(d)
    goal = shift + [d, 0.]
    direction = goal / np.linalg.norm(goal)
    rotation = np.stack((direction, [-direction[1], direction[0]]), axis=1)
    lines, expected = [], []
    for a, b in bank.early_routes.PATHS.values():
        line = bank.swept_clearance.line(np.linalg.norm(goal), a, b, rotation)
        lines.append(line)
        path = np.outer([0., .25, .75, 1.], goal) + np.outer([0., a, b, 0.], [-direction[1], direction[0]])
        np.testing.assert_allclose(line, path, atol=1e-14)
        points = scenes[:, :5]
        radius = world2d.RADIUS + bank.POST
        hit = np.zeros(points.shape[:2], bool)
        for start, end in zip(path[:-1], path[1:], strict=True):
            ab = end - start
            ac, bc = points - start, points - end
            hit |= (np.linalg.norm(ac, axis=-1) <= radius) | (np.linalg.norm(bc, axis=-1) <= radius)
            height = np.abs(ab[0] * ac[..., 1] - ab[1] * ac[..., 0]) / np.linalg.norm(ab)
            hit |= ((ac @ ab) > 0.) & ((bc @ ab) < 0.) & (height <= radius)
        expected.append(~np.any(hit & (np.arange(5) < counts[:, None]), axis=1))
    _, clear = bank.evaluate(scenes, counts, reflects, np.empty((0, 9)), np.empty((0, 6)), np.stack(lines))
    np.testing.assert_array_equal(clear, np.stack(expected, axis=1))
