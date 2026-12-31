import numpy as np
import pytest

from robot import cause_report, mirror_route, return_scan, route_menu
from spider import forage2d, world2d


def sweep():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    return samples, walls


@pytest.mark.parametrize("yaw", [0., np.pi / 2])
def test_the_narrower_motion_reverses_the_worst_case_but_not_the_centre_beam(yaw):
    samples, walls = sweep()
    samples[:, 2] = yaw
    samples[-3:-1, 2] += np.radians([10., -10.])
    samples[-3:-1, 3] = [.46, .76]
    original, first = cause_report.replay(samples, walls, [1.2, 0.], route_menu.Scan("residual", None))
    assert original.reduced and original.goal == 3 and first == .24
    for rule in mirror_route.RULES:
        scan, bend = cause_report.replay(samples, walls, [1.2, 0.], mirror_route.Approach(None, rule))
        assert not mirror_route.preferences(scan.wide)["worst"]
        sign = -1 if rule in ("worst", "mirror") else 1
        assert bend == sign * first
        assert scan.goal == (7 if sign == -1 else 3)
        np.testing.assert_allclose(scan.destination(0, np.array([1.2, 0.]), yaw), [1.2, sign * .12])
        assert scan.axis[0] == pytest.approx(yaw + sign * np.arctan(.1))
        assert scan.distance[0] == pytest.approx(np.hypot(1.2, .12))


def test_a_visual_detour_without_an_echo_is_not_a_mirror_opportunity():
    samples, walls = sweep()
    walls[-1, 2:5] = .76
    _, first = cause_report.replay(samples, walls, [1.30, 0.], route_menu.Scan("residual", None))
    scan, bend = cause_report.replay(samples, walls, [1.30, 0.], mirror_route.Approach(None, "mirror"))
    assert bend == first != 0. and scan.gaps is None


def test_each_scenario_keeps_the_same_bearing_across_returns_and_ties_keep_the_old_side():
    sites = np.array([[.25, .24], [.25, -.24], [.25, .24], [.25, .60], [.25, .60],
                      [.25, -.24], [.25, .24], [.25, .60], [.25, .24], [.25, .60]])
    gaps = mirror_route.margins(sites, 1., 0, .24, .5)
    np.testing.assert_allclose(gaps[:, :2], 0.)
    np.testing.assert_allclose(gaps[:, -1], .36)
    assert mirror_route.preferences(gaps) == dict(mirror=True, axis=True, worst=False, mean=True)
    gaps[1] = gaps[0] + 5e-13
    assert not mirror_route.preferences(gaps)["mean"]
