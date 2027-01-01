import math

import numpy as np
import pytest

from robot import cause_report, coverage_audit, return_scan, route_menu, target_search, view_coverage
from spider import forage2d, world2d


@pytest.mark.parametrize("mode", view_coverage.MODES)
def test_route_keeps_a_detour_seen_only_before_the_last_frame(mode):
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((len(return_scan.LOOKS), 7), forage2d.WALL_REACH)
    walls[-2, 3] = .76
    _, expected = cause_report.replay(samples, walls, [1.6, 0.], route_menu.Scan("residual", None))
    _, bend = cause_report.replay(samples, walls, [1.6, 0.], view_coverage.Scan(mode, None))
    assert bend == expected != 0.


def test_repeated_views_and_sector_shadows_do_not_complete_both_pairs():
    memory = view_coverage.Coverage(True, np.array([[1., 0.], [.66, 0.]]))
    clear = np.full(7, 2.)
    for _ in range(3):
        memory.observe([0., 0.], 0., clear)
    assert not memory.last.any()
    memory.observe([0., 0.], math.radians(24.), np.full(7, .5))
    np.testing.assert_array_equal(memory.last, [[4, 0], [0, 0]])
    memory.observe([0., 0.], math.radians(24.), clear)
    np.testing.assert_array_equal(memory.last, [[5, 0], [5, 0]])


def test_a_pair_can_expire_between_forecast_exposures():
    memory = view_coverage.Coverage(True, np.array([[1., 0.]]))
    for yaw in [0.] + [math.pi] * 9:
        memory.observe([0., 0.], yaw, np.full(7, 2.))
    field, angle = np.array([[True]]), np.array([[math.radians(-21.)]])
    assert memory.matches(field, angle, 1).all()
    assert not memory.matches(field, angle, 2).any()


@pytest.mark.parametrize("mode", ["age", "pair"])
def test_forecast_matches_frame_pairs_with_a_moving_origin_and_delayed_gyro(mode):
    rng = np.random.default_rng(457)
    poses = rng.uniform([-1., -1., -3.], [1., 1., 3.], (15, 3))
    walls = rng.uniform(.55, 2., (len(poses), 7))
    yaw = rng.uniform(-1., 1., len(poses))
    baseline = coverage_audit.reconstruct(mode, poses, walls, yaw, 0)
    memory = view_coverage.Coverage(mode == "pair")
    for pose, sectors, prior, (expected, _) in zip(poses, walls, yaw, baseline, strict=True):
        memory.observe(pose[:2], pose[2], sectors)
        np.testing.assert_array_equal(memory.scores(prior), expected)


def test_no_switch_until_a_blank_turn_and_no_reentry_after_one_sighting(monkeypatch):
    def parent(self, o, *args):
        self.trigger = 0
        self.views.append(None)
        return np.array([[.8, 0., 0.]]), None

    monkeypatch.setattr(target_search.BeforeMark, "decide", parent)
    scan = view_coverage.Scan("pause", None)
    turns = []
    for i, yaw in enumerate([0., 3., -3., 0., math.tau, 7., 7., 8., 9.]):
        o = dict(seen=[i == 6], heading=[yaw])
        command, _ = scan.decide(o, None, None, np.zeros((1, 4)))
        turns.append(command[0, 0])
    assert turns == [.8, .8, .8, .8, 0., .8, .8, .8, .8]
