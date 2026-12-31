from types import SimpleNamespace

import numpy as np
import pytest

from robot import early_routes, envelope_route, rank_routes, return_scan, swept_clearance as sweep, swept_pairs
from spider import forage2d, step_guard, world2d


def test_departure_frame_uses_the_last_sweep_and_the_pose_before_each_view():
    samples = np.zeros((1 + 6 * return_scan.RATE, 4))
    samples[:, 3] = world2d.SONAR_MAX
    walls = np.full((6, 7), forage2d.WALL_REACH)
    samples[5, 3] = .4
    walls[0, 3] = .6
    assert not len(sweep.endpoints(samples, walls))
    samples[6, 3] = .5
    samples[9, 2] = np.pi / 2
    walls[1, 3] = forage2d.WALL_NEAR[3]
    samples[-1, :3] = 1., 0., np.pi / 2
    sites = sweep.endpoints(samples, walls)
    np.testing.assert_allclose(sites[0], [0., .5 - world2d.SONAR_X], atol=1e-12)
    depths = np.linspace(step_guard.LEG_EDGE[3], forage2d.WALL_NEAR[3], 3)
    np.testing.assert_allclose(sites[1:], np.column_stack((depths + forage2d.CAMERA_X, np.ones(3))))


def test_turning_parts_and_segments_against_an_independent_distance():
    boxes = np.array([[[-.24, -.05], [.24, .05]], [[.25, -.04], [.3, .04]]])
    line = np.array([[0., 0.], [1., 0.], [1., 0.]])
    path = np.array([[0., 0., 0.], [.9, 0., np.pi / 2]])
    for y in (.2, .245, .35):
        sites = np.array([[.9, y], [-1., .02]])
        disc, _, parts = envelope_route.gaps(sites, path, boxes)
        np.testing.assert_allclose(sweep.closest(sites, line, path, boxes),
                                   (y - world2d.RADIUS, disc, parts), atol=1e-12)
    assert np.isposinf(sweep.closest(np.empty((0, 2)), line, path, boxes)).all()


def test_pursuit_uses_both_offsets_and_never_runs_beyond_the_clock():
    scan = SimpleNamespace(axis=[np.pi / 2], distance=[1.2])
    paths = dict(zip(early_routes.PATHS, sweep.routes(scan, np.pi / 2, 10), strict=True))
    line, tapered = paths["taper+36"]
    np.testing.assert_allclose(line[1:3], [[.3, .36], [.9, .18]])
    held = paths["hold+36"][1]
    assert held[held[:, 0] > .75, 1].max() > tapered[tapered[:, 0] > .75, 1].max() + .05
    assert all(len(path) == 11 for _, path in sweep.routes(scan, 0., 63))


def test_clearance_can_only_reorder_eligible_actions_and_breaks_ties_by_history():
    scores = np.zeros((len(rank_routes.MENU), 4))
    gaps = np.full((3, len(early_routes.PATHS)), np.inf)
    assert set(sweep.choose(scores, gaps).values()) == {"spinhold"}
    scores[1:4] = [[1., 0., .2, 1.], [1., 0., .8, 1.], [1., 0., 1., -.1]]
    assert set(sweep.choose(scores, gaps).values()) == {rank_routes.select(scores)}
    gaps[2, :2] = -.1, -.2
    assert sweep.choose(scores, gaps)["parts"] == "straight"
    gaps[0, 0] = np.nan
    with pytest.raises(ValueError):
        sweep.choose(scores, gaps)


def test_post_ranking_excludes_wall_strikes_and_clear_misses_and_splits_ties():
    paths = [dict(clean=1, obstacle="", touch=0), dict(clean=0, obstacle="leg2", touch=1),
             dict(clean=0, obstacle="x1", touch=1), dict(clean=0, obstacle="", touch=0)]
    scores = np.array([[3., 2., 9., 1.], [1., 2., 9., 1.], [0., 0., 9., 1.]])
    result = swept_pairs.compare({}, paths, scores, -scores)
    assert result["pairs"] == result["wall"] == 1
    assert (result["reported_line"], result["reported_follow"], result["reported_parts"]) == (1., 0., .5)
    assert result["survey_line"] == 0.
    paths[1]["obstacle"] = "x-1"
    assert swept_pairs.compare({}, paths, scores, scores)["reported_line"] is None
    missing = swept_pairs.compare(dict(departure=0), [], None, None)
    assert missing["pairs"] == 0 and missing["survey_parts"] is None
