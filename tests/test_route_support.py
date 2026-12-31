import math

import numpy as np
import pytest

from robot import cause_report, rank_routes, return_scan, route_support as rs, route_support_report as report
from spider import forage2d, world2d


def test_contradictory_ranges_are_not_votes_and_no_beam_is_not_free():
    points = np.array([[1., 0.], [0., 1.]])
    rays = np.array([[0., 0., 1., 0., r, r] for r in (.9, 1.1)])
    for readings in (rays, np.repeat(rays, [8, 1], axis=0)):
        np.testing.assert_array_equal(rs.support(points, readings, .2), [[1, 0, 1, 0], [0, 0, 0, 1]])
    clipped = np.array([[0., 0., 1., 0., .15, .35]])
    np.testing.assert_array_equal(rs.support(np.array([[.2, 0.]]), clipped, .2), [[0, 1, 0, 0]])


def test_sensor_origin_and_direction_change_which_points_are_seen():
    poses = np.array([[0., 0., 0.], [0., 0., math.pi / 2], [1., 0., 0.]])
    high = np.full((3, 1), .9)
    rays = rs.beams(poses, .1, np.zeros(1), high, high, 4.)
    x = np.array([[1., 0.]])
    np.testing.assert_array_equal(rs.support(x, rays[:1], .2), [[0, 1, 0, 0]])
    np.testing.assert_array_equal(rs.support(x, rays[1:], .2), [[0, 0, 0, 1]])


def test_sweep_omits_early_returns_and_history_places_camera_one_poll_before_decision():
    samples = np.zeros((31, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((6, len(forage2d.WALL_ANGLES)), forage2d.WALL_REACH)

    def features(method):
        return rs.coverage(samples, walls, 0., 1., 0., method)[0].reshape(2, 3, 3, 4)

    unknown = features("history")
    assert unknown[..., 3].all() and not unknown[..., :3].any()
    samples[5, 3] = 1.2
    walls[0, 3] = 1.2
    np.testing.assert_array_equal(features("sweep"), unknown)
    assert features("history")[:, 1, 1, 2].tolist() == [1., 1.]
    samples[4, 2] = math.pi
    assert features("history")[:, 1, 1, 2].tolist() == [1., 0.]
    samples[6, 3] = .3
    assert features("sweep")[0, 1, 1, 0] > 0.


def test_online_support_preserves_a_nonzero_default_when_no_route_is_better():
    reports = np.zeros((return_scan.BLOCK + 1, 4))
    reports[:, 3] = world2d.SONAR_MAX
    reports[-1, 3] = .47
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    old = rank_routes.Scan(None, elapsed=len(walls))
    _, expected = cause_report.replay(reports[1:], walls, [1., 0.], old)
    assert expected
    for method in ("paired", "sweep", "history"):
        scan = rs.Scan(None, False, lambda x: np.zeros((len(x), 4)), method)
        scan.polls, scan.ranges = reports, walls
        _, bend = cause_report.replay(reports[1:], walls, [1., 0.], scan)
        assert bend == expected and scan.choice == "spinhold"
        np.testing.assert_array_equal(scan.inputs, rs.inputs(old, reports, walls, method))


def test_after_step_the_default_is_the_new_search_even_without_a_departure():
    case = dict(spinhold=dict(bend=".24"), reveal=dict(bend=""), straight=dict(bend="0.0"))
    report.shifted(case, None)
    assert case["reveal-history"] is case["reveal"]
    case["reveal"] = dict(bend="0.0", goal="3")
    with pytest.raises(ValueError):
        report.shifted(case, None)
    report.shifted(case, dict(bend=0., goal=3, history="spinhold", paired="straight", sweep="spinhold"))
    assert case["reveal-history"] is case["reveal"]
    assert case["reveal-paired"] is case["straight"]
