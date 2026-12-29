import math

import numpy as np

from robot import room_check as room
from spider import forage2d


def test_both_a_reported_disc_and_a_missed_green_patch_remove_whole_rays():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[200:220, 205:216, 1] = 180  # left of centre, while the reported disc is on the right
    mats = [[forage2d.WALL_ANGLES[1], 1., 8.]]
    assert room.masked(frame, mats).tolist() == [True, True, True, False, True, False, False]
    row = dict(pos=[2., 1.], heading=math.pi / 2, mats=mats, walls=[1., 1., 1., 1., 1., 2., 0.535])
    view = room.scan(row, frame)
    np.testing.assert_allclose(view.hits, [[2., 2.1]])  # centre only, not the max range or rounded near bound
    assert np.all(view.free[:, 0] <= 2. + 1e-9)
    assert np.max(view.free[:, 1]) > 2.1


def view(points):
    return room.Scan(np.asarray(points, float).reshape(-1, 2), np.empty((0, 2)), 0)


def test_controls_exclude_a_shared_boundary_and_remove_local_odometry_offsets():
    log = [dict(time=41.01, pos=[0., 0.]), dict(time=65.01, pos=[4., 2.]), dict(time=65.02, pos=[4., 2.])]
    shape = np.array([[0.9, -0.32], [1., 0.], [0.9, 0.35]])
    views = [view(shape), view(shape + [3.8, 2.]), view(shape + [3.8, 2.])]
    positions = np.array([[0., 0.], [0.2, 0.], [0.2, 0.]])
    rows = list(room.controls(log, views, positions))
    assert len(rows) == 8
    assert all(r["index"] == 2 and r["choice"] == "right" and r["pairs1"] == 3 for r in rows)


def test_a_later_frame_can_resolve_a_tie_but_not_at_the_look():
    log = [dict(time=t, pos=[0., 0.]) for t in (1., 2., 30., 35., 35.01)]
    shape = [[1., -0.4], [1., 0.], [1., 0.4]]
    views = [view(shape), None, view(shape[:2]), view(shape[2:]), view([[2., 0.]])]
    ref = room.patch(log, views, 1)
    for after, expected in ((0., -1), (5., 0)):
        visit = room.patch(log, views, 2, after)
        right = room.fit(ref, visit, np.zeros(2))
        wrong = room.fit(ref, visit, np.array([-1., 0.]))
        assert wrong.pairs == 0
        assert room.choose(right, wrong) == expected
        assert room.choose(wrong, right) == (1 if expected == 0 else -1)
        assert room.choose(right, right) == -1


def test_repeated_endpoints_do_not_outvote_conflicting_free_space():
    hits = np.array([[1., -0.4], [1., 0.], [1., 0.4]])
    free = hits + [0.6, 0.]
    ref = room.Patch(room.cells(np.vstack([hits, free])), room.cells(np.empty((0, 2))))
    visit = room.Patch(room.cells(np.repeat(hits, 8, axis=0)), room.cells(free))
    wrong = room.fit(ref, visit, np.array([2., 0.]))
    for a, b in ((ref, visit), (visit, ref)):
        result = room.fit(a, b, np.zeros(2))
        assert result.pairs == result.conflicts == 3
        assert room.choose(result, wrong) == -1
