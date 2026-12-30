import math

import numpy as np

from robot import cause_report, return_causes as f, return_scan, route_menu, visual_route
from spider import forage2d, world2d


def test_disc_is_fixed_in_odometry_and_ranges_start_at_the_moving_lens():
    poses = np.zeros((5, 3))
    poses[0, 0] = -.2
    poses[1, 2] = np.pi
    poses[2, 2] = np.radians(4.)
    ranges = f.edges(poses, 0., 1.)[0]
    np.testing.assert_allclose(ranges[[0, 4], 3], [.975, .775])
    assert ranges[1].min() >= forage2d.WALL_REACH
    assert ranges[2, 3] < .78
    poses[:, :2] = poses[:, :2] @ np.array([[0., 1.], [-1., 0.]]) + [1., 3.]
    poses[:, 2] += np.pi / 2
    np.testing.assert_allclose(ranges, f.edges(poses, np.pi / 2, 1.)[0])


def test_near_limit_is_censored_but_a_missing_or_too_short_report_never_votes():
    near = forage2d.WALL_NEAR
    assert f.compatible(near, near / 2).all()
    assert not f.compatible(near + .01, near / 2).any()
    assert not f.compatible(near, 2 * near).any()
    assert not f.compatible(np.full(7, forage2d.WALL_REACH), near).any()


def test_spread_can_reject_an_off_axis_detour_without_picking_a_third_path():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((5, 7), forage2d.WALL_REACH)
    walls[-1, 2] = .76
    angle = math.radians(4.)
    scan, bend = cause_report.replay(samples, walls, [math.cos(angle), math.sin(angle)])
    assert scan.proposal and scan.keep == dict(centre=True, spread=False) and not bend
    assert not scan.omit[0].any() and scan.omit[:, -1, 2].any()
    assert walls[-1, 2] == .76
    walls[-1, 2], walls[-1, 1] = forage2d.WALL_REACH, .76
    scan, bend = cause_report.replay(samples, walls, [1., 0.])
    assert bend == scan.proposal and scan.keep == dict(centre=True, spread=True)


def test_omitting_a_report_restores_older_evidence_and_preserves_echoes():
    samples = np.zeros((return_scan.BLOCK, 4))
    walls = np.full((5, 7), forage2d.WALL_REACH)
    walls[-2:, 3] = .72
    echoes = np.array([[.45, -.35]])
    omit = np.zeros((2, 5, 7), bool)
    omit[0, -1, 3] = True
    omit[1, -2:, 3] = True
    costs = f.alternatives(samples, walls, omit, 0., 1.3, echoes, 1, None)
    older = np.array([[.82, 0., 2. ** -.5]])
    np.testing.assert_allclose(costs[0], visual_route.costs(1.3, echoes, older)[:2])
    assert costs[0, 0] > costs[1, 0] > 1.3


def test_aiming_at_the_rim_does_not_move_the_reflector():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    samples[0, 2:] = .4, .98
    walls = np.full((5, 7), forage2d.WALL_REACH)
    walls[-1, 4] = .7
    scan, bend = cause_report.replay(samples, walls, [1., 0.], f.Scan("centre", None))
    assert scan.axis[0] < 0. and scan.distance[0] < 1.
    assert scan.omit[0, -1, 4] and scan.proposal == -.12 and not bend
    menu, _ = cause_report.replay(samples, walls, [1., 0.], route_menu.Scan("regret", None))
    np.testing.assert_array_equal(menu.table[1:, [0, 2]], scan.comparison)
