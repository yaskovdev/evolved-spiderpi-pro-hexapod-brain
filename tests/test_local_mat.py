import math

import numpy as np

from spider.local_mat import LocalMat


def look(time, **changes):
    return dict(time=time, seen=[True], heading=[0.], pos=[[0., 0.]], bearing=[0.], distance=[1.]) | changes


def test_target_survives_a_map_jump_without_moving_relative_to_the_body():
    local = LocalMat(1)
    raw = look(0, pan=[math.pi / 2], bearing=[math.pi / 2], which=[9])
    mapped = dict(raw, which=[-1], pos=[[7., 1.]], heading=[-math.pi / 2])
    np.testing.assert_allclose(local.target(raw, mapped, "refused"), [[8.1, 1., 0., 1.]])
    raw = look(3, pos=[[0., 0.4]], seen=[False], distance=[np.nan])
    mapped = dict(raw, which=[-1], pos=[[0., -1.]], heading=[0.])
    np.testing.assert_allclose(local.target(raw, mapped, "refused")[0, :2], [0., -0.3], atol=1e-12)
    assert mapped["which"] == [-1] and mapped["pos"] == [[0., -1.]]


def test_only_fresh_looks_restart_the_clock_and_sleep_clears_the_target():
    local = LocalMat(1)
    local.update(look(0), False)
    stale = look(10, frame_fresh=[False], distance=[1.9])
    np.testing.assert_allclose(local.update(stale, True), [[1.1, 0.]])
    assert np.isnan(local.update(look(13, seen=[False]), False)).all()
    local.update(look(14), True)
    local.update(look(15, asleep=[1.]), False)
    assert np.isnan(local.update(look(16, seen=[False]), False)).all()


def test_consistent_views_fuse_but_a_different_disc_replaces_the_old_one():
    local = LocalMat(1)
    local.update(look(0, distance=[1.6]), True)
    raw = look(1, distance=[0.8], pos=[[0.7, 0.]])
    assert np.isnan(local.target(raw, dict(raw, which=[0]), "refused")[0, 0])
    np.testing.assert_allclose(local.update(look(2, seen=[False]), False), [[1.62, 0.]])
    np.testing.assert_allclose(local.update(look(3, distance=[0.7]), True), [[0.8, 0.]])
